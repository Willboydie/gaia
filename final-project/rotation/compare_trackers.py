#!/usr/bin/env python3
"""
COMP0241 Task 3, Step 2 exploration: which way of pairing surface points
between frames works best on our globe?

Every method starts from the same frame and the same region (the inner 70 % of
the disc), and is shown on the same 10 frames. Each method runs in the way it
would be used for real:

  klt          Shi-Tomasi corners + pyramidal Lucas-Kanade, frame to frame
               through EVERY video frame, forward-backward check each step.
  klt_steps    The same tracker, but only fed the 10 shown frames (2 s steps),
               to show what a keyframe-style gap does to it.
  orb / sift
               Detect + describe in frame 0 and in each shown frame, then match
               frame 0 -> frame k directly (ratio test + mutual check).
  dis          Dense inverse-search optical flow between consecutive shown
               frames, sampled on a grid and chained, forward-backward check.
  direct       No point pairs at all: lift frame 0's pixels onto the sphere,
               then find the rotation R that makes frame k's brightness match
               (coarse-to-fine Gauss-Newton). A grid of points carried by R is
               drawn so it can be judged the same way.

For every method and every shown frame k we also:
  * lift frame-0 and frame-k positions to unit vectors on the sphere (Step 1),
    fit a rotation with RANSAC + Kabsch (Step 4) and mark the outliers red;
  * measure appearance consistency: NCC between the 21x21 patch at the point
    in frame 0 and the patch at its tracked position in frame k.

Outputs (in --out):
  tracks_<method>.jpg   the 10 frames with tracks, trails and outliers
  patches_<method>.jpg  patches around 8 tracks across the 10 frames: a good
                        tracker shows the same texture all the way along
  overview.jpg          all methods on the last frame, side by side
  summary.png           alive / inlier / NCC / omega curves for all methods
  metrics.json          the numbers behind the plots

Usage (from final-project/):
  python -m rotation.compare_trackers ../videos/arducam_20261130_152127_422.mp4
      [--start 20] [--gap 2] [--n 10] [--f 800] [--out rotation/out]

The focal length is an ASSUMPTION until the camera is calibrated. It only
affects the sphere lifting (RANSAC colouring, omega, the direct method), not
the image-space trackers themselves.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ao_position.main import Calib, _silhouette_points, sphere_from_silhouette  # noqa: E402
from image_segmentation.main import segment  # noqa: E402

INNER = 0.70            # start points inside this fraction of the disc radius
MAX_PTS = 300           # points per method (cap), so counts are comparable
GRID = 22               # px spacing of the dense / direct grid
FB_THR = 0.5            # px, forward-backward limit for KLT per step
FB_THR_DIS = 1.0        # px, forward-backward limit for DIS per step
RATIO = 0.8             # Lowe ratio test
RANSAC_PX = 3.0         # inlier threshold, in pixels at the disc centre
PATCH = 21              # NCC patch size
LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


# ====================================================================== sphere
@dataclass
class Globe:
    mask: np.ndarray        # HxW uint8, 255 = globe
    C: np.ndarray           # centre, camera frame, in globe radii
    centre_px: np.ndarray   # projection of C
    radius_px: float        # apparent radius (f * tan alpha)
    inner: np.ndarray       # HxW uint8, inner INNER disc on the globe


def fit_globe(img: np.ndarray, calib: Calib) -> Globe:
    mask = segment(img)
    sph = sphere_from_silhouette(_silhouette_points(mask, img), calib, 1.0)
    if sph is None:
        raise RuntimeError("sphere fit failed on a shown frame")
    C, alpha = sph
    c = project(C[None], calib)[0]
    r = float(calib.K[0, 0] * np.tan(alpha))
    inner = np.zeros_like(mask)
    cv2.circle(inner, (int(round(c[0])), int(round(c[1]))), int(INNER * r), 255, -1)
    return Globe(mask, C, c, r, inner & mask)


def rays(px: np.ndarray, calib: Calib) -> np.ndarray:
    n = cv2.undistortPoints(px.reshape(-1, 1, 2).astype(np.float64), calib.K, calib.dist)
    r = np.column_stack([n.reshape(-1, 2), np.ones(len(px))])
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def lift(px: np.ndarray, g: Globe, calib: Calib) -> np.ndarray:
    """Pixels -> unit vectors from the sphere centre (Step 1). NaN if missed."""
    out = np.full((len(px), 3), np.nan)
    ok = np.all(np.isfinite(px), axis=1)
    if not ok.any():
        return out
    d = rays(px[ok], calib)
    b = d @ g.C
    disc = b * b - g.C @ g.C + 1.0
    hit = disc >= 0
    t = b - np.sqrt(np.where(hit, disc, 0))
    n = t[:, None] * d - g.C
    n[~hit] = np.nan
    out[ok] = n
    return out


def project(X: np.ndarray, calib: Calib) -> np.ndarray:
    p, _ = cv2.projectPoints(X.reshape(-1, 1, 3).astype(np.float64), np.zeros(3), np.zeros(3),
                             calib.K, calib.dist)
    return p.reshape(-1, 2)


def kabsch(P: np.ndarray, Q: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """R minimising sum w |q - R p|^2 (Step 4)."""
    w = np.ones(len(P)) if w is None else w
    H = (P * w[:, None]).T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def ang(Q: np.ndarray, RP: np.ndarray) -> np.ndarray:
    return np.arccos(np.clip(np.sum(Q * RP, axis=1), -1, 1))


def ransac_rotation(P, Q, w, thr, rng, iters=400):
    """Returns (R, inlier mask, residual angles) or None."""
    n = len(P)
    if n < 3:
        return None
    best = np.zeros(n, bool)
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        if abs(P[i] @ P[j]) > 0.9995:
            continue
        R = kabsch(P[[i, j]], Q[[i, j]])
        inl = ang(Q, P @ R.T) < thr
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < 3:
        return None
    for _ in range(2):
        R = kabsch(P[best], Q[best], w[best])
        res = ang(Q, P @ R.T)
        best = res < thr
    return R, best, res


def rot_angle(R: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


# ===================================================================== methods
def inner_corners(grey: np.ndarray, g: Globe) -> np.ndarray:
    p = cv2.goodFeaturesToTrack(grey, MAX_PTS, 0.005, 10, mask=g.inner, blockSize=7)
    return p.reshape(-1, 2).astype(np.float32)


def inner_grid(g: Globe) -> np.ndarray:
    ys, xs = np.mgrid[GRID // 2:g.mask.shape[0]:GRID, GRID // 2:g.mask.shape[1]:GRID]
    pts = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float32)
    pts = pts[g.inner[pts[:, 1].astype(int), pts[:, 0].astype(int)] > 0]
    if len(pts) > MAX_PTS:
        pts = pts[np.linspace(0, len(pts) - 1, MAX_PTS).astype(int)]
    return pts


class KLT:
    """Pyramidal LK with a forward-backward check, fed one frame at a time."""

    def __init__(self, grey0: np.ndarray, g0: Globe):
        self.p = inner_corners(grey0, g0)
        self.alive = np.ones(len(self.p), bool)
        self.prev = grey0
        self.secs = 0.0
        self.calls = 0

    def feed(self, grey: np.ndarray):
        t = time.perf_counter()
        idx = np.flatnonzero(self.alive)
        if len(idx):
            p = self.p[idx].reshape(-1, 1, 2)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, grey, p, None, **LK)
            pb, stb, _ = cv2.calcOpticalFlowPyrLK(grey, self.prev, p1, None, **LK)
            fb = np.linalg.norm((pb - p).reshape(-1, 2), axis=1)
            ok = (st.ravel() == 1) & (stb.ravel() == 1) & (fb < FB_THR)
            self.p[idx] = p1.reshape(-1, 2)
            self.alive[idx[~ok]] = False
        self.prev = grey
        self.secs += time.perf_counter() - t
        self.calls += 1

    def positions(self) -> np.ndarray:
        out = self.p.astype(np.float64).copy()
        out[~self.alive] = np.nan
        return out


def run_descriptor(kind: str, greys, globes):
    if kind == "orb":
        det = cv2.ORB_create(nfeatures=4000, fastThreshold=5, edgeThreshold=15, patchSize=15)
        norm = cv2.NORM_HAMMING
    elif kind == "sift":
        det = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.02)
        norm = cv2.NORM_L2
    else:
        raise ValueError(kind)
    bf = cv2.BFMatcher(norm)
    t0 = time.perf_counter()
    kp0, des0 = det.detectAndCompute(greys[0], globes[0].inner)
    order = np.argsort([-k.response for k in kp0])[:MAX_PTS]
    kp0 = [kp0[i] for i in order]
    des0 = des0[order]
    tracks = np.full((len(kp0), len(greys), 2), np.nan)
    tracks[:, 0] = [k.pt for k in kp0]
    secs = time.perf_counter() - t0
    ero = np.ones((15, 15), np.uint8)
    for k in range(1, len(greys)):
        t = time.perf_counter()
        kpk, desk = det.detectAndCompute(greys[k], cv2.erode(globes[k].mask, ero))
        if desk is None or len(kpk) < 2:
            continue
        knn = bf.knnMatch(des0, desk, k=2)
        back = {m.queryIdx: m.trainIdx for m in bf.match(desk, des0)}
        for pair in knn:
            if len(pair) < 2:
                continue
            m, m2 = pair
            if m.distance < RATIO * m2.distance and back.get(m.trainIdx) == m.queryIdx:
                tracks[m.queryIdx, k] = kpk[m.trainIdx].pt
        secs += time.perf_counter() - t
    return tracks, secs / len(greys)


def sample(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear sample of a 1- or 2-channel float image at (N,2) points."""
    m = pts.astype(np.float32).reshape(-1, 1, 2)
    out = cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(len(pts), -1)


def run_dis(greys, globes):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    p = inner_grid(globes[0]).astype(np.float64)
    tracks = np.full((len(p), len(greys), 2), np.nan)
    tracks[:, 0] = p
    alive = np.ones(len(p), bool)
    secs = 0.0
    for k in range(1, len(greys)):
        t = time.perf_counter()
        fwd = dis.calc(greys[k - 1], greys[k], None)
        bwd = dis.calc(greys[k], greys[k - 1], None)
        p1 = p + sample(fwd, p)
        pb = p1 + sample(bwd, p1)
        alive &= np.linalg.norm(pb - p, axis=1) < FB_THR_DIS
        p = p1
        tracks[alive, k] = p[alive]
        secs += time.perf_counter() - t
    return tracks, secs / (len(greys) - 1)


def run_direct(greys, globes, calib: Calib):
    """Fit R(frame 0 -> frame k) directly to brightness, via the sphere model."""
    g0 = globes[0]
    ys, xs = np.nonzero(g0.inner[::3, ::3])
    px0 = np.column_stack([xs * 3, ys * 3]).astype(np.float64)
    n0 = lift(px0, g0, calib)
    ok = np.all(np.isfinite(n0), axis=1)
    px0, n0 = px0[ok], n0[ok]
    f0 = greys[0].astype(np.float32) / 255
    w = np.zeros(3)
    Rs = [np.eye(3)]
    secs = 0.0
    for k in range(1, len(greys)):
        t = time.perf_counter()
        gk = globes[k]
        fk = greys[k].astype(np.float32) / 255
        for sigma in (4.0, 2.0, 1.0):
            I0 = cv2.GaussianBlur(f0, (0, 0), sigma)
            Ik = cv2.GaussianBlur(fk, (0, 0), sigma)
            v0 = sample(I0, px0).ravel()
            v0 = (v0 - v0.mean()) / (v0.std() + 1e-9)
            vin = Ik[gk.inner > 0]
            ak, sk = vin.mean(), vin.std() + 1e-9

            def resid(wv, sel=None):
                R = cv2.Rodrigues(wv)[0]
                n = (n0 if sel is None else n0[sel]) @ R.T
                X = gk.C + n
                vis = np.sum(n * X, axis=1) < -0.15     # facing the camera, off the limb
                uv = project(X, calib)
                r = (sample(Ik, uv).ravel() - ak) / sk - (v0 if sel is None else v0[sel])
                return r, vis

            lam = 1e-3
            for _ in range(12):
                r, vis = resid(w)
                sel = np.flatnonzero(vis)
                r = r[sel]
                wt = np.minimum(1.0, 1.0 / np.maximum(np.abs(r), 1e-9))   # Huber, c = 1
                eps = 2e-3
                J = np.empty((len(sel), 3))
                for j in range(3):
                    e = np.zeros(3)
                    e[j] = eps
                    J[:, j] = (resid(w + e, sel)[0] - resid(w - e, sel)[0]) / (2 * eps)
                sw = np.sqrt(wt)
                Jw, rw = J * sw[:, None], r * sw
                A = Jw.T @ Jw
                gvec = Jw.T @ rw
                cost = rw @ rw
                while True:
                    step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), gvec)
                    rn = resid(w + step, sel)[0] * sw
                    if rn @ rn < cost:
                        w = w + step
                        lam = max(lam / 3, 1e-6)
                        break
                    lam *= 5
                    if lam > 1e4:
                        step = np.zeros(3)
                        break
                if np.linalg.norm(step) < 1e-6:
                    break
        Rs.append(cv2.Rodrigues(w)[0])
        secs += time.perf_counter() - t

    # draw it like the others: a grid of points carried by R
    grid = inner_grid(g0).astype(np.float64)
    ng = lift(grid, g0, calib)
    tracks = np.full((len(grid), len(greys), 2), np.nan)
    tracks[:, 0] = grid
    for k in range(1, len(greys)):
        n = ng @ Rs[k].T
        X = globes[k].C + n
        vis = np.sum(n * X, axis=1) < 0
        uv = project(X, calib)
        tracks[vis, k] = uv[vis]
    return tracks, secs / (len(greys) - 1), Rs


# ===================================================================== metrics
def patch(img: np.ndarray, p) -> np.ndarray:
    return cv2.getRectSubPix(img, (PATCH, PATCH), (float(p[0]), float(p[1]))).astype(np.float32)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def evaluate(tracks, greys, globes, calib, times, rng):
    """Kill points that leave the globe, then RANSAC + NCC per shown frame."""
    N, F, _ = tracks.shape
    for k in range(F):
        p = tracks[:, k]
        ok = np.all(np.isfinite(p), axis=1)
        xi = np.clip(np.nan_to_num(p[:, 0]).astype(int), 0, globes[k].mask.shape[1] - 1)
        yi = np.clip(np.nan_to_num(p[:, 1]).astype(int), 0, globes[k].mask.shape[0] - 1)
        off = ok & (globes[k].mask[yi, xi] == 0)
        tracks[off, k] = np.nan
    n0 = lift(tracks[:, 0], globes[0], calib)
    outlier = np.zeros((N, F), bool)
    rows = []
    for k in range(F):
        alive = np.all(np.isfinite(tracks[:, k]), axis=1)
        row = dict(frame=k, t=times[k] - times[0], alive=int(alive.sum()), total=N)
        nk = lift(tracks[:, k], globes[k], calib)
        good = alive & np.all(np.isfinite(nk), axis=1) & np.all(np.isfinite(n0), axis=1)
        if k > 0:
            dk = rays(np.nan_to_num(tracks[:, k]), calib)
            wgt = np.clip(-np.sum(np.nan_to_num(nk) * dk, axis=1), 0.05, 1)
            fit = ransac_rotation(n0[good], nk[good], wgt[good], RANSAC_PX / globes[0].radius_px, rng)
            if fit is not None:
                R, inl, res = fit
                idx = np.flatnonzero(good)
                outlier[idx[~inl], k] = True
                th = rot_angle(R)
                row.update(inliers=int(inl.sum()), inlier_ratio=float(inl.mean()),
                           median_res_px=float(np.median(res[inl]) * globes[0].radius_px),
                           omega_deg_s=float(np.degrees(th) / (times[k] - times[0])))
            nccs = [ncc(patch(greys[0], tracks[i, 0]), patch(greys[k], tracks[i, k]))
                    for i in np.flatnonzero(alive)]
            still = [ncc(patch(greys[0], tracks[i, 0]), patch(greys[k], tracks[i, 0]))
                     for i in np.flatnonzero(alive)]
            row.update(ncc=float(np.mean(nccs)) if nccs else None,
                       ncc_zero_motion=float(np.mean(still)) if still else None)
        rows.append(row)
    return tracks, outlier, rows


# ===================================================================== drawing
PANEL_W = 460
FONT = cv2.FONT_HERSHEY_SIMPLEX
INK = (235, 238, 240)
BAR = (32, 28, 24)


def crop_box(g: Globe, shape):
    ys, xs = np.nonzero(g.mask)
    pad = 30
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, shape[1])
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, shape[0])
    return x0, y0, x1, y1


def colours(tracks, g0: Globe):
    """Hue from the start angle around the disc centre: a clean rotation field
    gives smooth colour bands, so a wrong match stands out. Greens to violets,
    to contrast with the orange globe."""
    p = tracks[:, 0]
    a = np.arctan2(p[:, 1] - g0.centre_px[1], p[:, 0] - g0.centre_px[0])
    hue = (50 + 100 * (a + np.pi) / (2 * np.pi)).astype(np.uint8)
    hsv = np.stack([hue, np.full_like(hue, 255), np.full_like(hue, 255)], 1)[None]
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0].tolist()


def text(img, s, org, scale=0.48, col=INK, th=1):
    cv2.putText(img, s, org, FONT, scale, col, th, cv2.LINE_AA)


def draw_panel(frame, tracks, outlier, k, box, cols, head1, head2, trails=True):
    x0, y0, x1, y1 = box
    s = PANEL_W / (x1 - x0)
    img = cv2.resize(frame[y0:y1, x0:x1], (PANEL_W, int(round((y1 - y0) * s))), interpolation=cv2.INTER_AREA)
    img = (img * 0.82).astype(np.uint8)              # dim a little so marks read

    def P(p):
        return (int(round((p[0] - x0) * s * 16)), int(round((p[1] - y0) * s * 16)))

    for i in range(len(tracks)):
        if not np.all(np.isfinite(tracks[i, k])):
            continue
        bad = outlier[i, k]
        c = (40, 40, 255) if bad else tuple(int(v) for v in cols[i])
        if trails and k > 0:
            # trail through the positions RANSAC accepted in their own frame
            pts = [P(tracks[i, j]) for j in range(k + 1)
                   if np.all(np.isfinite(tracks[i, j])) and (j == k or not outlier[i, j])]
            cv2.polylines(img, [np.array(pts, np.int32)], False, c, 1, cv2.LINE_AA, shift=4)
        q = P(tracks[i, k])
        if bad:
            d = 5 * 16
            for a, b in (((q[0] - d, q[1] - d), (q[0] + d, q[1] + d)), ((q[0] - d, q[1] + d), (q[0] + d, q[1] - d))):
                cv2.line(img, a, b, (0, 0, 0), 4, cv2.LINE_AA, shift=4)
                cv2.line(img, a, b, c, 2, cv2.LINE_AA, shift=4)
        else:
            cv2.circle(img, q, 3 * 16, (0, 0, 0), -1, cv2.LINE_AA, shift=4)
            cv2.circle(img, q, int(2.2 * 16), c, -1, cv2.LINE_AA, shift=4)
    bar = np.full((46, PANEL_W, 3), BAR, np.uint8)
    text(bar, head1, (10, 19), 0.52, INK, 1)
    text(bar, head2, (10, 39), 0.44, (190, 196, 200), 1)
    return np.vstack([bar, img])


def heads(row, F):
    h1 = f"frame {row['frame'] + 1}/{F}   t = +{row['t']:.0f} s"
    if row["frame"] == 0:
        return h1, f"start: {row['total']} points"
    h2 = f"alive {row['alive']}/{row['total']}"
    if "inlier_ratio" in row:
        h2 += f"  inl {100 * row['inlier_ratio']:.0f}%"
    if row.get("ncc") is not None:
        h2 += f"  NCC {row['ncc']:.2f}"
    return h1, h2


def title_bar(width, name, blurb, extra):
    bar = np.full((64, width, 3), (20, 17, 14), np.uint8)
    text(bar, name, (14, 28), 0.8, (255, 255, 255), 2)
    text(bar, blurb, (14, 52), 0.5, (200, 205, 210), 1)
    tw = cv2.getTextSize(extra, FONT, 0.5, 1)[0][0]
    text(bar, extra, (width - tw - 14, 28), 0.5, (200, 205, 210), 1)
    return bar


def legend_bar(width):
    bar = np.full((34, width, 3), (20, 17, 14), np.uint8)
    x = 14
    for c, s in (((120, 220, 80), "tracked point + trail (colour = start angle; neighbours should move together)"),
                 ((40, 40, 255), "x  RANSAC outlier: disagrees with one rigid rotation of the sphere")):
        cv2.circle(bar, (x + 6, 17), 5, c, -1, cv2.LINE_AA)
        text(bar, s, (x + 18, 22), 0.45, (200, 205, 210), 1)
        x += 18 + cv2.getTextSize(s, FONT, 0.45, 1)[0][0] + 30
    return bar


def save_tracks_image(path, frames, tracks, outlier, rows, box, cols, name, blurb, ms):
    F = len(frames)
    panels = [draw_panel(frames[k], tracks, outlier, k, box, cols, *heads(rows[k], F)) for k in range(F)]
    gap = 6
    h = panels[0].shape[0]
    # 10 frames stay 2 x 5, as in the first run. 11 frames (a 20 s window at
    # 2 s steps) use 3 x 4, with the last cell left blank.
    if F == 10:
        n_cols, n_rows = 5, 2
    else:
        n_cols = 4
        n_rows = (F + n_cols - 1) // n_cols
    blank = np.full_like(panels[0], 14)
    padded = panels + [blank] * (n_rows * n_cols - F)
    row_w = PANEL_W * n_cols + gap * (n_cols - 1)
    canvas_rows = []
    for r in range(n_rows):
        row = []
        for c in range(n_cols):
            row += [padded[r * n_cols + c], np.full((h, gap, 3), 14, np.uint8)]
        canvas_rows += [np.hstack(row[:-1]), np.full((gap, row_w, 3), 14, np.uint8)]
    body = np.vstack(canvas_rows[:-1])
    last = rows[-1]
    extra = (f"last frame: alive {last['alive']}/{last['total']}, "
             f"inliers {100 * last.get('inlier_ratio', 0):.0f}%, "
             f"NCC {last['ncc'] if last.get('ncc') is not None else float('nan'):.2f}, {ms:.1f} ms/frame")
    img = np.vstack([title_bar(body.shape[1], name, blurb, extra), body, legend_bar(body.shape[1])])
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return panels[-1]


def save_patch_image(path, greys, tracks, outlier, cols, name, n_show=8):
    F = tracks.shape[1]
    alive_last = np.all(np.isfinite(tracks[:, -1]), axis=1)
    good = np.flatnonzero(alive_last & ~outlier[:, -1])
    bad = np.flatnonzero(alive_last & outlier[:, -1])
    lost = np.flatnonzero(~alive_last)
    pick = list(good[np.linspace(0, len(good) - 1, min(len(good), n_show - min(2, len(bad)))).astype(int)]) if len(good) else []
    pick += list(bad[:n_show - len(pick)])
    pick += list(lost[:max(0, n_show - len(pick))])
    S = 3
    P = 33
    tile = P * S
    lab = 120
    rows = []
    head = np.full((28, lab + F * (tile + 4), 3), (20, 17, 14), np.uint8)
    for k in range(F):
        text(head, f"frame {k + 1}", (lab + k * (tile + 4) + 18, 19), 0.45)
    rows.append(head)
    for i in pick:
        row = np.full((tile + 4, lab + F * (tile + 4), 3), (20, 17, 14), np.uint8)
        state = "outlier" if outlier[i, -1] else ("lost" if not alive_last[i] else "kept")
        cv2.circle(row, (14, tile // 2), 6, (40, 40, 255) if state == "outlier" else tuple(int(v) for v in cols[i]), -1, cv2.LINE_AA)
        text(row, f"track {i}", (26, tile // 2 - 2), 0.45)
        text(row, state, (26, tile // 2 + 16), 0.42, (170, 176, 180))
        # one contrast stretch per row, taken from the frame-1 patch, so the
        # washed-out globe texture is visible and columns stay comparable
        ref = cv2.getRectSubPix(greys[0], (P, P), (float(tracks[i, 0, 0]), float(tracks[i, 0, 1]))).astype(np.float32)
        lo, hi = np.percentile(ref, 2), np.percentile(ref, 98)
        for k in range(F):
            x = lab + k * (tile + 4)
            p = tracks[i, k]
            if np.all(np.isfinite(p)):
                pt = cv2.getRectSubPix(greys[k], (P, P), (float(p[0]), float(p[1]))).astype(np.float32)
                pt = np.clip((pt - lo) / max(hi - lo, 1.0) * 255, 0, 255).astype(np.uint8)
                pt = cv2.cvtColor(cv2.resize(pt, (tile, tile), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
                c = tile // 2
                for a_, b_ in (((c - 9, c), (c - 3, c)), ((c + 3, c), (c + 9, c)),
                               ((c, c - 9), (c, c - 3)), ((c, c + 3), (c, c + 9))):
                    cv2.line(pt, a_, b_, (255, 160, 0), 2)
                if outlier[i, k]:
                    cv2.rectangle(pt, (0, 0), (tile - 1, tile - 1), (40, 40, 255), 3)
            else:
                pt = np.full((tile, tile, 3), 60, np.uint8)
                text(pt, "lost", (30, tile // 2 + 5), 0.5, (150, 150, 150))
            row[2:2 + tile, x:x + tile] = pt
        rows.append(row)
    body = np.vstack(rows)
    tb = np.full((40, body.shape[1], 3), (20, 17, 14), np.uint8)
    text(tb, f"{name}: 33x33 px around each tracked point. A correct track keeps the same texture under the crosshair.",
         (12, 26), 0.5, (230, 232, 235))
    cv2.imwrite(str(path), np.vstack([tb, body]), [cv2.IMWRITE_JPEG_QUALITY, 92])


def save_overview(path, last_panels, names):
    h = max(p.shape[0] for p in last_panels)
    tiles = []
    for p, n in zip(last_panels, names):
        lab = np.full((30, PANEL_W, 3), (20, 17, 14), np.uint8)
        text(lab, n, (10, 21), 0.6, (255, 255, 255), 1)
        t = np.vstack([lab, p, np.full((h - p.shape[0], PANEL_W, 3), 14, np.uint8)])
        tiles.append(t)
    while len(tiles) % 4:
        tiles.append(np.full_like(tiles[0], 14))
    gap = 6
    rws = []
    for r in range(0, len(tiles), 4):
        rw = []
        for t in tiles[r:r + 4]:
            rw += [t, np.full((t.shape[0], gap, 3), 14, np.uint8)]
        rws += [np.hstack(rw[:-1]), np.full((gap, PANEL_W * 4 + gap * 3, 3), 14, np.uint8)]
    body = np.vstack(rws[:-1])
    tb = np.full((40, body.shape[1], 3), (20, 17, 14), np.uint8)
    text(tb, "All methods on the last frame, with full trails since frame 1", (12, 26), 0.6, (255, 255, 255), 1)
    cv2.imwrite(str(path), np.vstack([tb, body]), [cv2.IMWRITE_JPEG_QUALITY, 90])


def save_summary(path, results, times):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array(times) - times[0]
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.2), constrained_layout=True)
    for key, r in results.items():
        rows = r["rows"]
        ks = [row for row in rows if row["frame"] > 0]
        tt = [row["t"] for row in ks]
        axs[0].plot([0] + tt, [1] + [row["alive"] / row["total"] for row in ks], marker="o", ms=3, label=r["name"])
        axs[1].plot(tt, [row.get("inlier_ratio", np.nan) for row in ks], marker="o", ms=3)
        axs[2].plot(tt, [row["ncc"] if row.get("ncc") is not None else np.nan for row in ks], marker="o", ms=3)
        axs[3].plot(tt, [row.get("omega_deg_s", np.nan) for row in ks], marker="o", ms=3)
    # Full-rate KLT is the historical baseline. A subset run (2 s KLT, DIS,
    # direct) has no "klt" entry, so use the 2 s tracker, then any method.
    if "klt" in results:
        base_key = "klt"
    elif "klt_steps" in results:
        base_key = "klt_steps"
    else:
        base_key = next(iter(results))
    base = [np.nan if row.get("ncc_zero_motion") is None else row["ncc_zero_motion"]
            for row in results[base_key]["rows"][1:]]
    axs[2].plot(t[1:], base, "k--", lw=1, label="no-motion baseline")
    axs[0].set(title="Points still tracked", xlabel="seconds after frame 1", ylabel="fraction of start points", ylim=(0, 1.05))
    axs[1].set(title="RANSAC inliers (one rigid rotation)", xlabel="seconds after frame 1", ylabel="fraction of tracked points", ylim=(0, 1.05))
    axs[2].set(title="Appearance match (21x21 NCC vs frame 1)", xlabel="seconds after frame 1", ylabel="mean NCC")
    axs[3].set(title="Rotation rate from the fit", xlabel="seconds after frame 1", ylabel="deg / s")
    axs[2].legend(loc="lower left", fontsize=8)
    for a in axs:
        a.grid(alpha=0.3)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=len(results), fontsize=9)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ======================================================================== main
METHODS = {
    "klt": ("KLT, every frame", "Shi-Tomasi corners, pyramidal Lucas-Kanade through all 30 fps frames, forward-backward check"),
    "klt_steps": ("KLT, 2 s steps", "Same tracker, fed only the shown frames (keyframe-sized gaps)"),
    "orb": ("ORB matching", "Binary descriptors, frame 1 matched directly to each frame (ratio 0.8 + mutual check)"),
    "sift": ("SIFT matching", "Float descriptors, frame 1 matched directly to each frame (ratio 0.8 + mutual check)"),
    "dis": ("DIS dense flow", "Dense optical flow between shown frames, sampled on a 22 px grid and chained"),
    "direct": ("Direct sphere fit", "No point pairs: rotation fitted to brightness via the sphere model; grid carried by R"),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=20.0, help="start time, s")
    ap.add_argument("--gap", type=float, default=2.0, help="time between shown frames, s")
    ap.add_argument("--n", type=int, default=10, help="number of shown frames")
    ap.add_argument("--f", type=float, default=800.0, help="ASSUMED focal length, px (until calibrated)")
    ap.add_argument("--calib", default=None, help="npz with K (and dist); overrides --f")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "out"))
    ap.add_argument("--only", default=None, help="comma-separated subset of methods")
    a = ap.parse_args(argv)

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    calib = (Calib.load(a.calib) if a.calib else
             Calib(np.array([[a.f, 0, W / 2], [0, a.f, H / 2], [0, 0, 1.0]])))
    start = int(round(a.start * fps))
    step = int(round(a.gap * fps))
    out = Path(a.out) / f"{Path(a.video).stem}_s{a.start:g}_g{a.gap:g}"
    out.mkdir(parents=True, exist_ok=True)
    keys = list(METHODS) if a.only is None else a.only.split(",")

    # ---- one pass through the video: keep the shown frames, feed KLT every frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames, greys, globes, times = [], [], [], []
    klt = None
    print(f"reading {step * (a.n - 1) + 1} frames from frame {start} ...")
    for i in range(step * (a.n - 1) + 1):
        ok, f = cap.read()
        if not ok:
            sys.exit(f"video ended at frame {start + i}")
        grey = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if i % step == 0:
            print(f"  shown frame {i // step + 1}: video frame {start + i}, segmenting ...")
            frames.append(f)
            greys.append(grey)
            globes.append(fit_globe(f, calib))
            times.append((start + i) / fps)
        if "klt" in keys:
            if i == 0:
                klt = KLT(grey, globes[0])
                klt_tracks = np.full((len(klt.p), a.n, 2), np.nan)
                klt_tracks[:, 0] = klt.p
            else:
                klt.feed(grey)
                if i % step == 0:
                    klt_tracks[:, i // step] = klt.positions()
    cap.release()
    g0 = globes[0]
    print(f"globe: centre px ({g0.centre_px[0]:.1f}, {g0.centre_px[1]:.1f}), radius {g0.radius_px:.1f} px, "
          f"|C| = {np.linalg.norm(g0.C):.2f} radii")

    rng = np.random.default_rng(0)
    box = crop_box(g0, frames[0].shape)
    results, last_panels = {}, []
    for key in keys:
        name, blurb = METHODS[key]
        print(f"{name} ...")
        if key == "klt":
            tracks, ms = klt_tracks, 1000 * klt.secs / max(klt.calls, 1)
        elif key == "klt_steps":
            kk = KLT(greys[0], g0)
            tracks = np.full((len(kk.p), a.n, 2), np.nan)
            tracks[:, 0] = kk.p
            for k in range(1, a.n):
                kk.feed(greys[k])
                tracks[:, k] = kk.positions()
            ms = 1000 * kk.secs / kk.calls
        elif key in ("orb", "sift"):
            tracks, s = run_descriptor(key, greys, globes)
            ms = 1000 * s
        elif key == "dis":
            tracks, s = run_dis(greys, globes)
            ms = 1000 * s
        elif key == "direct":
            tracks, s, _ = run_direct(greys, globes, calib)
            ms = 1000 * s
        else:
            sys.exit(f"unknown method {key}")
        tracks, outlier, rows = evaluate(tracks, greys, globes, calib, times, rng)
        cols = colours(tracks, g0)
        last_panels.append(save_tracks_image(out / f"tracks_{key}.jpg", frames, tracks, outlier, rows,
                                             box, cols, name, blurb, ms))
        save_patch_image(out / f"patches_{key}.jpg", greys, tracks, outlier, cols, name)
        results[key] = dict(name=name, ms_per_frame=ms, rows=rows)
        last = rows[-1]
        print(f"   last frame: alive {last['alive']}/{last['total']}, inliers {last.get('inlier_ratio', float('nan')):.2f}, "
              f"NCC {last.get('ncc') or float('nan'):.3f}, omega {last.get('omega_deg_s', float('nan')):.4f} deg/s, {ms:.1f} ms/frame")

    save_overview(out / "overview.jpg", last_panels, [results[k]["name"] for k in keys])
    if results:
        save_summary(out / "summary.png", results, times)
    meta = dict(video=a.video, start_s=a.start, gap_s=a.gap, n=a.n, fps=fps, K=calib.K.tolist(),
                focal_assumed=a.calib is None, frames=[start + k * step for k in range(a.n)],
                globe0=dict(centre_px=g0.centre_px.tolist(), radius_px=g0.radius_px, C=g0.C.tolist()))
    (out / "metrics.json").write_text(json.dumps(dict(meta=meta, results=results), indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
