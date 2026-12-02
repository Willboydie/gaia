"""
Tests for ao_position.main (Task 2).

Run from the project root:
    python -m pytest tests/ao_position_test.py -v

All tests use synthetic scenes with known ground truth: a textured sphere
rendered by an ideal pinhole camera at a known height and pitch.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root
from ao_position.main import (  # noqa: E402
    AO, Calib, Floor, _dominant_period, centroid, floor_from_chessboard,
    floor_from_pose, measure, plot_trajectory, sphere_from_silhouette,
    swing_stats, track,
)

# ---------------------------------------------------------------- scene setup
W, H, F = 1280, 720, 900.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
CAL = Calib(K)
D = 1.0  # AO diameter (m)


def R_world_to_cam(pitch_deg):
    """World: X right, Y forward, Z up. Camera: x right, y down, z forward,
    pitched up by pitch_deg, no roll."""
    th = np.deg2rad(pitch_deg)
    x = [1, 0, 0]
    z = [0, np.cos(th), np.sin(th)]
    y = np.cross(z, x)
    return np.array([x, y, z])


def world_to_cam(Xw, cam_h, pitch):
    return R_world_to_cam(pitch) @ (np.asarray(Xw, float) - [0, 0, cam_h])


def render_sphere(C, R=D / 2, w=W, h=H, k=K, seed=0):
    """Image of a blue/white textured sphere centred at C (camera frame)."""
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    r = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)], -1)
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    d = np.linalg.norm(C)
    inside = r @ (C / d) > np.cos(np.arcsin(R / d))
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (150, 145, 140), np.uint8)
    img = cv2.add(img, rng.integers(0, 30, img.shape, dtype=np.uint8))
    tex = cv2.resize(rng.random((24, 40)), (w, h)) > 0.55
    globe = np.where(tex[..., None], (235, 235, 235), (185, 95, 25)).astype(np.uint8)
    img[inside] = globe[inside]
    return img


def silhouette_pixels(C, R, n=360, k=K, dist=None):
    """Exact silhouette: the tangent cone of the sphere, projected."""
    d = np.linalg.norm(C)
    a = C / d
    alpha = np.arcsin(R / d)
    u = np.cross(a, [0, 1, 0]); u /= np.linalg.norm(u)
    v = np.cross(a, u)
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rays = (np.cos(alpha) * a[None] +
            np.sin(alpha) * (np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v))
    p, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), k,
                             np.zeros(5) if dist is None else dist)
    return p.reshape(-1, 2)


# ---------------------------------------------------------------- 2a centroid
def test_centroid_of_disc():
    m = np.zeros((200, 300), np.uint8)
    cv2.circle(m, (120, 80), 40, 255, -1)
    cx, cy = centroid(m)
    assert abs(cx - 120) < 0.5 and abs(cy - 80) < 0.5


def test_centroid_empty_mask():
    assert centroid(np.zeros((50, 50), np.uint8)) is None


def test_measure_image_only():
    C = np.array([0.3, -0.2, 6.0])
    ao = measure(render_sphere(C))
    assert isinstance(ao, AO) and ao.found
    assert ao.mask.shape == (H, W)
    p, _ = cv2.projectPoints(C.reshape(1, 3), np.zeros(3), np.zeros(3), K, np.zeros(5))
    assert np.hypot(*(np.array(ao.centroid) - p.ravel())) < 3.0  # px
    assert ao.centre_3d is None and ao.height is None  # no calib given


def test_measure_reuses_mask():
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (500, 300), 80, 255, -1)
    ao = measure(np.zeros((H, W, 3), np.uint8), mask=m)
    assert abs(ao.centroid[0] - 500) < 0.5 and ao.ellipse is None


# ---------------------------------------------------------------- 2c geometry
@pytest.mark.parametrize("C", [[0.0, 0.0, 5.0], [1.2, -0.8, 7.0], [-0.5, 0.6, 3.0]])
def test_sphere_from_exact_silhouette(C):
    C = np.array(C)
    C_est, _ = sphere_from_silhouette(silhouette_pixels(C, D / 2), CAL, D / 2)
    assert np.linalg.norm(C_est - C) < 1e-3 * np.linalg.norm(C)


def test_sphere_with_lens_distortion():
    C = np.array([0.8, -0.4, 5.0])
    dist = np.array([-0.25, 0.08, 0.0, 0.0, 0.0])
    px = silhouette_pixels(C, D / 2, dist=dist)
    C_est, _ = sphere_from_silhouette(px, Calib(K, dist), D / 2)
    assert np.linalg.norm(C_est - C) < 1e-3 * np.linalg.norm(C)


def test_sphere_from_partial_silhouette():
    """AO cut off by the frame: only ~35% of the outline visible."""
    C = np.array([0.4, -0.3, 6.0])
    px = silhouette_pixels(C, D / 2)[:125]
    C_est, _ = sphere_from_silhouette(px, CAL, D / 2)
    assert np.linalg.norm(C_est - C) < 1e-3 * np.linalg.norm(C)


def test_sphere_rejects_outliers():
    C = np.array([0.0, 0.0, 5.0])
    px = silhouette_pixels(C, D / 2)
    px[::20] += 25  # 5% of points badly off
    C_est, _ = sphere_from_silhouette(px, CAL, D / 2)
    assert np.linalg.norm(C_est - C) < 5e-3 * np.linalg.norm(C)


def test_floor_from_pose_level_camera():
    fl = floor_from_pose(1.5, 0)
    assert fl.height(np.zeros(3)) == pytest.approx(1.5)          # camera itself
    assert fl.height(np.array([0, 0, 10.0])) == pytest.approx(1.5)  # straight ahead
    assert fl.height(np.array([0, 1.5, 4.0])) == pytest.approx(0.0)  # 1.5 m below


@pytest.mark.parametrize("pitch", [-30, 0, 25, 60, 90])
def test_floor_from_pose_matches_world(pitch):
    fl = floor_from_pose(1.3, pitch)
    for Xw in [[0.5, 4.0, 3.0], [-1.0, 2.0, 0.0], [0.0, 6.0, 5.5]]:
        assert fl.height(world_to_cam(Xw, 1.3, pitch)) == pytest.approx(Xw[2], abs=1e-9)


def test_floor_from_chessboard():
    """Chessboard on the floor 2 m ahead of a camera 1.2 m up, pitched down."""
    cam_h, pitch, pattern, sq = 1.2, -35, (9, 6), 0.06
    # board texture (one square of white margin), 100 px per square
    ppsq = 100
    cols, rows = pattern[0] + 1, pattern[1] + 1
    tex = np.full(((rows + 2) * ppsq, (cols + 2) * ppsq), 255, np.uint8)
    for i in range(cols):
        for j in range(rows):
            if (i + j) % 2 == 0:
                tex[(j + 1) * ppsq:(j + 2) * ppsq, (i + 1) * ppsq:(i + 2) * ppsq] = 0
    # board corners in world (z = 0 floor), centred 2 m ahead
    bw, bh = (cols + 2) * sq, (rows + 2) * sq
    x0, y0 = -bw / 2, 2.0 - bh / 2
    world = np.array([[x0, y0 + bh, 0], [x0 + bw, y0 + bh, 0],
                      [x0 + bw, y0, 0], [x0, y0, 0]], float)
    cam = np.array([world_to_cam(p, cam_h, pitch) for p in world])
    img_pts = (K @ (cam / cam[:, 2:]).T).T[:, :2].astype(np.float32)
    tex_pts = np.float32([[0, 0], [tex.shape[1], 0],
                          [tex.shape[1], tex.shape[0]], [0, tex.shape[0]]])
    Hm = cv2.getPerspectiveTransform(tex_pts, img_pts)
    img = cv2.warpPerspective(tex, Hm, (W, H), borderValue=128)

    fl = floor_from_chessboard(img, CAL, pattern, sq)
    assert fl is not None, "chessboard not detected"
    up = R_world_to_cam(pitch) @ [0, 0, 1]
    assert fl.n @ up > 0.999
    assert fl.h0 == pytest.approx(cam_h, abs=0.02)


@pytest.mark.parametrize("cam_h,pitch,h_centre,fwd,lat", [
    (1.5, 20, 4.0, 6.0, 0.3),
    (1.2, 10, 3.0, 5.0, -0.8),
    (1.0, 60, 5.0, 2.5, 0.2),
])
def test_measure_height_end_to_end(cam_h, pitch, h_centre, fwd, lat):
    """Full pipeline: render -> segment -> 3D centre -> height of lowest point."""
    C = world_to_cam([lat, fwd, h_centre], cam_h, pitch)
    ao = measure(render_sphere(C), CAL, D, floor_from_pose(cam_h, pitch))
    assert ao.height == pytest.approx(h_centre - D / 2, abs=0.05)
    assert ao.distance == pytest.approx(np.linalg.norm(C), rel=0.02)
    assert np.linalg.norm(np.array(ao.centre_px) -
                          (K @ (C / C[2]))[:2]) < 3.0


def test_measure_height_ao_cut_off_by_frame():
    cam_h = 1.5
    C = world_to_cam([0.0, 5.0, cam_h + 1.75], cam_h, 0)  # top of AO off-image
    ao = measure(render_sphere(C), CAL, D, floor_from_pose(cam_h, 0))
    assert ao.height == pytest.approx(cam_h + 1.75 - D / 2, abs=0.05)


def test_calib_load(tmp_path):
    p = tmp_path / "calib.npz"
    np.savez(p, mtx=K, dist=np.array([[0.1, -0.05, 0, 0, 0]]))
    c = Calib.load(str(p))
    assert np.allclose(c.K, K) and c.dist.shape == (5,)


# ---------------------------------------------------------------- 2b tracking
@pytest.mark.parametrize("period", [1.5, 3.2, 5.0])
def test_dominant_period(period):
    fps = 15
    t = np.arange(int(12 * fps)) / fps
    d = np.sin(2 * np.pi * t / period)
    d += 0.05 * np.random.default_rng(0).standard_normal(len(t))
    assert _dominant_period(d, fps) == pytest.approx(period, rel=0.03)


def _fake_traj(n=200, fps=20.0, period=2.5, amp=10.0, missing=()):
    t = np.arange(n) / fps
    x = 300 + amp * np.sin(2 * np.pi * t / period)
    y = 200 + 0.2 * amp * np.cos(2 * np.pi * t / period)
    x[list(missing)] = np.nan
    y[list(missing)] = np.nan
    nan = np.full(n, np.nan)
    return dict(t=t, x=x, y=y, X=nan, Y=nan, Z=nan, fps=fps)


def test_swing_stats():
    s = swing_stats(_fake_traj(missing=[10, 11, 50]))
    assert s["n_frames"] == 200 and s["n_missing"] == 3
    assert s["x_p2p"] == pytest.approx(20.0, rel=0.02)
    assert s["x_std"] == pytest.approx(10 / np.sqrt(2), rel=0.05)
    assert s["x_period_s"] == pytest.approx(2.5, rel=0.03)
    assert "X_std" not in s  # no metric data


def test_plot_trajectory_saves(tmp_path):
    out = tmp_path / "traj.png"
    plot_trajectory(_fake_traj(), str(out), "test")
    assert out.exists() and out.stat().st_size > 1000


def test_track_video(tmp_path):
    """Short synthetic swing video -> tracked x amplitude and period."""
    w, h = W // 2, H // 2
    k = K.copy(); k[:2] /= 2
    fps, period, amp = 20, 2.0, 0.3
    path = str(tmp_path / "swing.mp4")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        pytest.skip("no mp4 encoder available")
    for i in range(80):  # 4 s = 2 periods
        C = np.array([amp * np.sin(2 * np.pi * i / fps / period), -0.8, 6.0])
        vw.write(render_sphere(C, w=w, h=h, k=k, seed=i))
    vw.release()

    tr = track(path, every=2, calib=Calib(k), diameter=D, verbose=False)
    assert len(tr["t"]) == 40 and tr["fps"] == pytest.approx(fps / 2)
    assert not np.isnan(tr["x"]).any()
    s = swing_stats(tr)
    assert s["X_p2p"] == pytest.approx(2 * amp, rel=0.1)
    assert s["x_period_s"] == pytest.approx(period, rel=0.1)


# ================================================================ visual mode
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _annotate(img, ao, trail=None):
    """Overlay: mask tint + outline, centroid (yellow x), ellipse centre (red o),
    projected 3D centre (magenta +), optional centroid trail, text."""
    vis = img.copy()
    m = ao.mask > 0
    vis[m] = (0.6 * vis[m] + (0, 100, 0)).astype(np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    t = max(1, round(max(img.shape[:2]) / 600))
    cv2.drawContours(vis, cnts, -1, (0, 255, 0), t)
    if trail is not None and len(trail) > 1:
        pts = np.array([p for p in trail if np.isfinite(p).all()], np.int32)
        if len(pts) > 1:
            cv2.polylines(vis, [pts], False, (0, 165, 255), 2 * t, cv2.LINE_AA)
    lines = []
    if ao.ellipse is not None:
        c = tuple(int(round(v)) for v in ao.ellipse[0])
        cv2.circle(vis, c, 4 * t, (0, 0, 255), t)
    if ao.centre_px is not None:
        c = tuple(int(round(v)) for v in ao.centre_px)
        cv2.drawMarker(vis, c, (255, 0, 255), cv2.MARKER_CROSS, 14 * t, t)
    if ao.found:
        c = tuple(int(round(v)) for v in ao.centroid)
        cv2.drawMarker(vis, c, (0, 255, 255), cv2.MARKER_TILTED_CROSS, 14 * t, 2 * t)
        lines.append(f"centroid ({ao.centroid[0]:.1f}, {ao.centroid[1]:.1f}) px")
    else:
        lines.append("AO NOT FOUND")
    if ao.distance is not None:
        lines.append(f"distance {ao.distance:.2f} m")
    if ao.height is not None:
        lines.append(f"height (bottom) {ao.height:.3f} m")
    for i, txt in enumerate(lines):
        _label(vis, txt, (8 * t, (22 + 24 * i) * t), t)
    return vis


def _label(img, txt, org, t=1):
    """White text on a dark box (readable on any background)."""
    font, sc = cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t
    (w, h), b = cv2.getTextSize(txt, font, sc, t)
    x, y = org
    cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + b + 2), (0, 0, 0), -1)
    cv2.putText(img, txt, (x, y), font, sc, (255, 255, 255), t, cv2.LINE_AA)


def _fit(img, max_w=1800):
    s = min(1.0, max_w / img.shape[1])
    return cv2.resize(img, None, fx=s, fy=s) if s < 1 else img


def inspect_images(images, n=0, out="", show=True, seed=0, **kw):
    """Step through images: original | annotated | mask.
    Any key = next, q = quit."""
    import time
    p = Path(images)
    paths = [p] if p.is_file() else sorted(q for q in p.rglob("*")
                                           if q.suffix.lower() in IMG_EXTS)
    if n and n < len(paths):
        rng = np.random.default_rng(seed)
        paths = [paths[i] for i in sorted(rng.choice(len(paths), n, replace=False))]
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
    for path in paths:
        img = cv2.imread(str(path))
        t0 = time.perf_counter()
        ao = measure(img, **kw)
        dt = time.perf_counter() - t0
        c = f"({ao.centroid[0]:7.1f}, {ao.centroid[1]:7.1f})" if ao.found else "not found"
        h = f"  height {ao.height:.3f} m" if ao.height is not None else ""
        print(f"{str(path):60s} {dt:.2f}s  centroid {c}{h}")
        side = np.hstack([img, _annotate(img, ao), cv2.cvtColor(ao.mask, cv2.COLOR_GRAY2BGR)])
        if out:
            cv2.imwrite(str(Path(out) / f"{path.parent.name}_{path.stem}.png"), side)
        if show:
            cv2.imshow("original | centroid x, ellipse centre o | mask  (any key = next, q = quit)",
                       _fit(side))
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    if show:
        cv2.destroyAllWindows()


def inspect_video(video, every=1, out="", show=True, motion=False, **kw):
    """Play a video with the centroid and its trail drawn on.
    space = pause/resume, q = quit. Ends with the trajectory plot (2b)."""
    if motion:
        from image_segmentation.motion import motion_prior, sample_frames
        kw["prior"] = motion_prior(sample_frames(video))
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise IOError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = None
    traj = {k: [] for k in ("t", "x", "y", "X", "Y", "Z")}
    trail, i, paused = [], 0, False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            ao = measure(frame, **kw)
            x, y = ao.centroid if ao.found else (np.nan, np.nan)
            X, Y, Z = ao.centre_3d if ao.centre_3d is not None else (np.nan,) * 3
            for k, v in zip(traj, (i / fps, x, y, X, Y, Z)):
                traj[k].append(v)
            trail.append((x, y))
            vis = _annotate(frame, ao, trail)
            _label(vis, f"t = {i / fps:.2f} s", (8, vis.shape[0] - 12))
            if out:
                if writer is None:
                    Path(out).mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(Path(out) / f"{Path(video).stem}_tracked.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps / every,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if show:
                cv2.imshow("centroid tracking  (space = pause, q = quit)", _fit(vis, 1280))
                key = cv2.waitKey(0 if paused else 1) & 0xFF
                if key == ord(" "):
                    paused = not paused
                elif key == ord("q"):
                    break
        i += 1
    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    traj = {k: np.asarray(v, float) for k, v in traj.items()}
    traj["fps"] = fps / every
    for k, v in swing_stats(traj).items():
        print(f"  {k:14s} {v}")
    plot_trajectory(traj, str(Path(out) / f"{Path(video).stem}_trajectory.png") if out else None,
                    Path(video).name)
    return traj


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Visual check of Task 2 on real images / video")
    ap.add_argument("--images", required=True, help="image, folder of images, or a video")
    ap.add_argument("--n", type=int, default=0, help="random sample size (images)")
    ap.add_argument("--every", type=int, default=1, help="every n-th frame (video)")
    ap.add_argument("--out", default="", help="save results here")
    ap.add_argument("--show", action="store_true", help="display windows (default unless --out)")
    ap.add_argument("--calib", help="npz with K and dist (for distance / height)")
    ap.add_argument("--diameter", type=float, help="AO diameter (m)")
    ap.add_argument("--cam-height", type=float, help="camera height above floor (m)")
    ap.add_argument("--pitch", type=float, default=0.0, help="camera pitch (deg, + up)")
    ap.add_argument("--motion", action="store_true", help="motion prior (video)")
    ap.add_argument("--colour-prior", help="learned colour prior .npz")
    a = ap.parse_args()

    if a.colour_prior:
        from image_segmentation.main import set_colour_prior
        set_colour_prior(a.colour_prior)
    kw = {}
    if a.calib:
        kw["calib"] = Calib.load(a.calib)
        kw["diameter"] = a.diameter
        if a.cam_height is not None:
            kw["floor"] = floor_from_pose(a.cam_height, a.pitch)
    show = a.show or not a.out
    if Path(a.images).suffix.lower() in VID_EXTS:
        inspect_video(a.images, a.every, a.out, show, motion=a.motion, **kw)
    else:
        inspect_images(a.images, a.n, a.out, show, **kw)
