#!/usr/bin/env python3
"""Measure the globe's limb on sampled frames and compare it with the tracker.

The lookback lifts every point with the tracker's ellipse centre and its mean
semi-axis as the radius. Here the limb is found directly. From the tracker
centre, 360 rays are sampled between 0.95 and 1.06 of the tracker radius on
the lightly blurred colour image. The limb on each ray is the first lasting
colour step going outward, refined to sub-pixel. Weak or outlying edges are
dropped, then the edge points are fitted three ways:

    circle   algebraic circle fit
    ellipse  cv2.fitEllipse with outlier rejection: mean semi-axis (no focal
             length involved), axis ratio and long-axis direction
    cone     sphere_from_silhouette with the pairs' camera (K and distortion):
             radius f tan(alpha) and the projected sphere centre. This is the radius and centre that
             the lift in the lookback is meant to have.

The measured cone radius and centre are then interpolated over the turn and
fed back into the saved pairs, scored with the three estimators from
rotation.diagnostics.

From final-project/ (PowerShell):

    C:\\Users\\Admin\\miniconda3\\python.exe -m rotation.limb_radius
    C:\\Users\\Admin\\miniconda3\\python.exe -m rotation.limb_radius --n 120
"""
from __future__ import annotations

import json
import sys
import time

# diagnostics first: it imports rotation.lookback before cv2.
from rotation.diagnostics import OUT, STEM, Data, _print_table, _row, score  # noqa: E402
from rotation.time_budget import VIDEO, Calib, sphere_from_silhouette  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

N_FRAMES = 60
N_RAYS = 360
SPAN = (0.95, 1.06)
STEP_PX = 0.25
MIN_DROP = 0.25          # colour step, as a share of the frame's median step
EDGE_SHARE = 0.5         # a peak and step this share of the ray's largest count as an edge
STEP_IN_PX = (2.0, 6.0)  # colour step measured between these distances either side
MAD_K = 3.5
N_OVERLAYS = 6
LIMB_DIR = OUT / "limb"


def edge_points(img, cx, cy, r):
    """Limb along rays from (cx, cy): the first lasting colour step going outward.

    Edge strength is the size of the RGB derivative along the ray. A candidate
    is a local peak of it that is also a step: the mean colour 2-6 px outside
    differs from the mean 2-6 px inside. Thin dark cracks on the globe are
    peaks but not steps. The limb is the innermost candidate above EDGE_SHARE
    of the ray's largest peak and largest step. Taking the largest peak alone,
    or the steepest drop of red minus blue, picks the beam edge beyond the
    white underside of the globe.
    """
    blur = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0)
    theta = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)
    near, far = int(round(STEP_IN_PX[0] / STEP_PX)), int(round(STEP_IN_PX[1] / STEP_PX))
    s = np.arange(SPAN[0] * r - STEP_IN_PX[1], SPAN[1] * r + STEP_IN_PX[1], STEP_PX)
    mx = (cx + np.outer(np.cos(theta), s)).astype(np.float32)
    my = (cy + np.outer(np.sin(theta), s)).astype(np.float32)
    prof = cv2.remap(blur, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    g = np.linalg.norm(np.gradient(prof, STEP_PX, axis=1), axis=2)
    # mean colour over [k+near, k+far) outside and (k-far, k-near] inside
    c = np.concatenate([np.zeros((N_RAYS, 1, 3), np.float32), np.cumsum(prof, axis=1)], axis=1)
    m = len(s)
    k_all = np.arange(far, m - far)
    out_mean = (c[:, k_all + far] - c[:, k_all + near]) / (far - near)
    in_mean = (c[:, k_all - near + 1] - c[:, k_all - far + 1]) / (far - near)
    step = np.zeros_like(g)
    step[:, k_all] = np.linalg.norm(out_mean - in_mean, axis=2)
    peak = np.zeros_like(g, bool)
    peak[:, 1:-1] = (g[:, 1:-1] >= g[:, :-2]) & (g[:, 1:-1] > g[:, 2:])
    peak[:, :far] = False
    peak[:, m - far:] = False
    strong = (peak & (g >= EDGE_SHARE * np.max(np.where(peak, g, 0), axis=1, keepdims=True))
              & (step >= EDGE_SHARE * step.max(axis=1, keepdims=True)))
    k = np.argmax(strong, axis=1)
    rows = np.arange(N_RAYS)
    drop = step[rows, k]
    # sub-pixel: parabola through the peak and its neighbours
    k = np.clip(k, 1, m - 2)
    y0, y1, y2 = g[rows, k - 1], g[rows, k], g[rows, k + 1]
    den = y0 - 2 * y1 + y2
    off = np.where(np.abs(den) > 1e-9, 0.5 * (y0 - y2) / den, 0.0)
    rad = s[k] + np.clip(off, -1, 1) * STEP_PX
    inside = (mx.min(1) >= 2) & (my.min(1) >= 2) & (mx.max(1) < img.shape[1] - 2) & (my.max(1) < img.shape[0] - 2)
    ok = inside & strong.any(axis=1) & (drop > MIN_DROP * np.median(drop[inside]))
    pts = np.column_stack([cx + rad * np.cos(theta), cy + rad * np.sin(theta)])
    return pts, ok, drop


def fit_circle(p):
    A = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
    b = (p ** 2).sum(1)
    (a, c, e), *_ = np.linalg.lstsq(A, b, rcond=None)
    return a, c, float(np.sqrt(e + a * a + c * c))


def robust_circle(p, ok):
    keep = ok.copy()
    for _ in range(4):
        if keep.sum() < 20:
            return None, keep
        a, c, r = fit_circle(p[keep])
        res = np.hypot(p[:, 0] - a, p[:, 1] - c) - r
        mad = 1.4826 * np.median(np.abs(res[keep])) + 1e-6
        keep = ok & (np.abs(res) < MAD_K * mad)
    return fit_circle(p[keep]), keep


def _ellipse_residual(p, ell):
    """Approximate distance in px from each point to the ellipse, outward positive."""
    (ex, ey), (ea, eb), deg = ell
    a, b = ea / 2.0, eb / 2.0
    t = np.radians(deg)
    d = p - np.array([ex, ey])
    x = d[:, 0] * np.cos(t) + d[:, 1] * np.sin(t)
    y = -d[:, 0] * np.sin(t) + d[:, 1] * np.cos(t)
    return (np.hypot(x / a, y / b) - 1.0) * np.sqrt(a * b)


def robust_ellipse(p, ok, keep):
    for _ in range(3):
        if keep.sum() < 20:
            return None, keep
        ell = cv2.fitEllipse(p[keep].astype(np.float32))
        res = _ellipse_residual(p, ell)
        mad = 1.4826 * np.median(np.abs(res[keep])) + 1e-6
        keep = ok & (np.abs(res) < MAD_K * mad)
    return cv2.fitEllipse(p[keep].astype(np.float32)), keep


def measure(img, cx, cy, r, calib):
    pts, ok, drop = edge_points(img, cx, cy, r)
    circ, keep_c = robust_circle(pts, ok)
    if circ is None:
        return None
    ell, keep = robust_ellipse(pts, ok, keep_c)
    if ell is None:
        return None
    (ex, ey), (ea, eb), deg = ell
    # direction of the long axis, in [0, 180) degrees from image x towards y
    major_deg = float(deg % 180.0) if ea >= eb else float((deg + 90.0) % 180.0)
    sph = sphere_from_silhouette(pts[keep], calib, 1.0)
    if sph is None:
        return None
    C, alpha = sph
    C = np.asarray(C, np.float64)
    c, _ = cv2.projectPoints(C.reshape(1, 1, 3), np.zeros(3), np.zeros(3), calib.K, calib.dist)
    cone_c = c.ravel()
    cone_r = float(calib.K[0, 0] * np.tan(alpha))
    res_c = np.hypot(pts[keep_c, 0] - circ[0], pts[keep_c, 1] - circ[1]) - circ[2]
    res_e = _ellipse_residual(pts[keep], ell)
    return {
        "tracker": [float(cx), float(cy), float(r)],
        "circle": [float(circ[0]), float(circ[1]), float(circ[2])],
        "ellipse": [float(ex), float(ey), 0.25 * float(ea + eb), float(ea / 2), float(eb / 2)],
        "ellipse_axis_ratio": float(max(ea, eb) / min(ea, eb)),
        "ellipse_major_deg": major_deg,
        "cone": [float(cone_c[0]), float(cone_c[1]), cone_r],
        "rays_used": int(keep.sum()),
        "circle_residual_rms_px": float(np.sqrt(np.mean(res_c ** 2))),
        "ellipse_residual_rms_px": float(np.sqrt(np.mean(res_e ** 2))),
        "_pts": pts, "_keep": keep, "_ok": ok,
    }


def overlay(img, m, path):
    vis = img.copy()
    tx, ty, tr = m["tracker"]
    kx, ky, kr = m["cone"]
    cv2.circle(vis, (int(round(tx * 4)), int(round(ty * 4))), int(round(tr * 4)), (0, 255, 0), 1, cv2.LINE_AA, 2)
    cv2.circle(vis, (int(round(kx * 4)), int(round(ky * 4))), int(round(kr * 4)), (255, 0, 255), 1, cv2.LINE_AA, 2)
    for (x, y), k, o in zip(m["_pts"], m["_keep"], m["_ok"]):
        colour = (0, 0, 255) if k else ((255, 128, 0) if o else (128, 128, 128))
        cv2.circle(vis, (int(round(x)), int(round(y))), 1, colour, -1)
    # zoomed limb crops: right, top, left, bottom
    crops = []
    for ang in (0, -90, 180, 90):
        a = np.radians(ang)
        x, y = int(round(kx + kr * np.cos(a))), int(round(ky + kr * np.sin(a)))
        x0, y0 = max(0, x - 30), max(0, y - 30)
        c = vis[y0:y0 + 60, x0:x0 + 60]
        c = cv2.copyMakeBorder(c, 0, 60 - c.shape[0], 0, 60 - c.shape[1], cv2.BORDER_CONSTANT)
        crops.append(cv2.resize(c, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
    strip = np.hstack(crops)
    scale = strip.shape[1] / vis.shape[1]
    top = cv2.resize(vis, (strip.shape[1], int(vis.shape[0] * scale)))
    cv2.imwrite(str(path), np.vstack([top, strip]))


def main() -> int:
    n = N_FRAMES
    if "--n" in sys.argv[1:]:
        n = int(sys.argv[sys.argv.index("--n") + 1])
    t0 = time.perf_counter()
    D = Data()
    calib = Calib(D.K, D.dist)
    frames = np.linspace(D.gap, D.n - 1, n).round().astype(int)
    overlay_at = set(frames[np.linspace(0, n - 1, N_OVERLAYS).round().astype(int)].tolist())
    LIMB_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    rows = []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if not ok:
            continue
        m = measure(img, D.cx[f], D.cy[f], D.r[f], calib)
        if m is None:
            print(f"  frame {f}: no fit", flush=True)
            continue
        if int(f) in overlay_at:
            overlay(img, m, LIMB_DIR / f"{STEM}_limb_f{int(f):05d}.png")
        m = {k: v for k, v in m.items() if not k.startswith("_")}
        m["frame"] = int(f)
        rows.append(m)
    cap.release()

    tr = np.array([r["tracker"] for r in rows])
    cone = np.array([r["cone"] for r in rows])
    circ = np.array([r["circle"] for r in rows])
    ell = np.array([r["ellipse"] for r in rows])
    fr = np.array([r["frame"] for r in rows])
    ratio = cone[:, 2] / tr[:, 2]
    print(f"\n{len(rows)} frames measured, rays kept median {np.median([r['rays_used'] for r in rows]):.0f}"
          f"/{N_RAYS}, residual rms median: circle "
          f"{np.median([r['circle_residual_rms_px'] for r in rows]):.2f} px, ellipse "
          f"{np.median([r['ellipse_residual_rms_px'] for r in rows]):.2f} px")
    ratio_e = np.array([r["ellipse_axis_ratio"] for r in rows])
    major = np.array([r["ellipse_major_deg"] for r in rows])
    # mean direction of an axis (period 180°): average the doubled angle
    dbl = np.exp(2j * np.radians(major))
    major_mean = float(np.degrees(np.angle(dbl.mean())) / 2 % 180)
    major_spread = float(np.degrees(np.sqrt(-2 * np.log(abs(dbl.mean())))) / 2)
    print(f"  ellipse axis ratio median {np.median(ratio_e):.4f} [{np.percentile(ratio_e, 25):.4f}, "
          f"{np.percentile(ratio_e, 75):.4f}];  long axis {major_mean:.1f}° ± {major_spread:.1f}° "
          f"(0° = image x, 90° = down)")
    print("  long axis by frame: " + "  ".join(
        f"{r['frame']}:{r['ellipse_major_deg']:.0f}°" for r in rows[::max(1, len(rows) // 12)]))
    print(f"  {'':<14} {'median':>8} {'IQR':>15}")

    def line(name, x, unit):
        q1, q2, q3 = np.percentile(x, [25, 50, 75])
        print(f"  {name:<14} {q2:8.3f} [{q1:6.3f}, {q3:6.3f}] {unit}")
        return {"median": float(q2), "q1": float(q1), "q3": float(q3)}

    summary = {
        "ellipse_axis_ratio": {"median": float(np.median(ratio_e)),
                               "q1": float(np.percentile(ratio_e, 25)),
                               "q3": float(np.percentile(ratio_e, 75))},
        "ellipse_major_deg": {"mean": major_mean, "circular_spread": major_spread},
        "cone_over_tracker_radius": line("cone / tracker", ratio, ""),
        "circle_over_tracker_radius": line("circle / tracker", circ[:, 2] / tr[:, 2], ""),
        "ellipse_over_tracker_radius": line("ellipse/tracker", ell[:, 2] / tr[:, 2], ""),
        "cone_minus_tracker_radius_px": line("cone - tracker", cone[:, 2] - tr[:, 2], "px"),
        "cone_minus_tracker_cx_px": line("cone cx - trk", cone[:, 0] - tr[:, 0], "px"),
        "cone_minus_tracker_cy_px": line("cone cy - trk", cone[:, 1] - tr[:, 1], "px"),
        "ellipse_minus_tracker_cx_px": line("ell cx - trk", ell[:, 0] - tr[:, 0], "px"),
        "ellipse_minus_tracker_cy_px": line("ell cy - trk", ell[:, 1] - tr[:, 1], "px"),
    }

    # Feed back into the pairs: interpolate the measured cone over the turn.
    idx = np.arange(D.n)
    r_interp = np.interp(idx, fr, cone[:, 2])
    dcx = np.interp(idx, fr, cone[:, 0] - tr[:, 0])
    dcy = np.interp(idx, fr, cone[:, 1] - tr[:, 1])
    k = float(np.median(ratio))
    trows = [
        _row("tracker", score(D.P0, D.P1, D)),
        _row(f"radius x{k:.4f}", score(*D.relift(r=D.r * k), D)),
        _row("cone radius", score(*D.relift(r=r_interp), D)),
        _row("cone radius+centre", score(*D.relift(cx=D.cx + dcx, cy=D.cy + dcy, r=r_interp), D)),
    ]
    # The silhouette is an ellipse with a fixed long axis: squeeze the pixels round.
    q = float(np.median(ratio_e))
    e_ratio = float(np.median(ell[:, 2] / tr[:, 2]))
    for label, kw in (
        (f"squeeze {q:.4f} @ {major_mean:.0f}°", dict(aniso=(q, major_mean))),
        (f"squeeze {q:.4f} @ 0°", dict(aniso=(q, 0.0))),
        (f"squeeze + radius x{e_ratio:.4f}", dict(aniso=(q, major_mean), r=D.r * e_ratio)),
    ):
        trows.append(_row(label, score(*D.relift(**kw), D)))
    _print_table("pairs lifted with the measured limb", trows)

    out = LIMB_DIR / f"{STEM}_limb.json"
    out.write_text(json.dumps({"video": VIDEO.name, "K": D.K.tolist(), "dist": D.dist.tolist(), "n_rays": N_RAYS,
                               "span": SPAN, "summary": summary, "rescored": trows,
                               "frames": rows}, indent=1), encoding="utf-8")
    print(f"\nwrote {out}\noverlays in {LIMB_DIR}\ntotal {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
