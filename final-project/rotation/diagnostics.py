#!/usr/bin/env python3
"""Where the turn error comes from, measured on the saved 2 s lookback pairs.

No video pass. Each saved vector is turned back into its pixel position: the
point on the sphere is the vector plus the sphere centre, and that projects
through the camera the lookback used (K and distortion from the pairs' JSON).
The pixels can then be lifted again with another centre, radius or camera.
A round trip with the saved camera reproduces the saved vectors; the error is
printed at load.

Every configuration is scored with three estimators of the 2 s turn:

    unsigned   the angle of the per-frame Kabsch rotation (what the pipeline uses)
    signed     that rotation vector projected on the mean spin axis
    axis fit   a one-angle fit about the mean spin axis, in closed form

Off-axis error always makes the unsigned angle larger, so the gap between
unsigned and the other two measures how much off-axis rotation adds.

Tests
    prediction   pipeline at GATE_PX and AGREE with the old ω Δt advance, the
                 window-scaled prediction, and the window prediction refitted
                 on its inliers
    centre       centre and radius smoothed over 0.5 s, 2 s, 10 s, the whole turn
    off-axis     rotation components regressed on the centre and radius change
                 over each 2 s window
    radius       radius scaled 0.95 to 1.05
    camera       focal lengths scaled 0.90 to 1.10, the other 640x480 mapping,
                 no distortion, principal point at the image centre
    drift        running angle minus the constant 360° line, fitted with a
                 straight line plus once- and twice-per-turn sinusoids

From final-project/ (PowerShell; the segmentation import crashes under Git Bash):

    C:\\Users\\Admin\\miniconda3\\python.exe -m rotation.diagnostics
    C:\\Users\\Admin\\miniconda3\\python.exe -m rotation.diagnostics --skip-pipeline
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# lookback first: it sets the thread variables before cv2 loads. Importing cv2
# before the segmentation chain crashes the interpreter on this machine.
from rotation.lookback import PERIOD_S, _advance, _camera  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from rotation.compare_trackers import ang, kabsch, rot_angle  # noqa: E402
from rotation.pair_pipeline import _ransac  # noqa: E402
from rotation.time_budget import VIDEO  # noqa: E402

PAIRS = Path(__file__).resolve().parent / "out" / "lookback" / "full_rotation_w2s_calibrated.npz"
OUT = Path(__file__).resolve().parent / "out" / "diagnostics"
STEM = PAIRS.stem.replace("_w2s_", "_")

GATE_PX = 2.0
AGREE = 0.95
SMOOTH_S = (0.5, 2.0, 10.0)
RADIUS_SCALE = (0.95, 0.97, 0.98, 0.99, 1.0, 1.01, 1.02, 1.03, 1.05)
FOCAL_SCALE = (0.90, 0.95, 0.98, 1.0, 1.02, 1.05, 1.10)
CHUNK = 2000


# ------------------------------------------------------------------ geometry
def rays_px(px, K, dist):
    """Unit rays through pixels, (..., 2) -> (..., 3), NaN where the pixel is NaN."""
    shape = px.shape[:-1]
    flat = px.reshape(-1, 2)
    out = np.full((len(flat), 3), np.nan)
    ok = np.isfinite(flat).all(1)
    if ok.any():
        n = cv2.undistortPoints(flat[ok].reshape(-1, 1, 2).astype(np.float64), K, dist).reshape(-1, 2)
        r = np.column_stack([n, np.ones(len(n))])
        out[ok] = r / np.linalg.norm(r, axis=1, keepdims=True)
    return out.reshape(shape + (3,))


def centre_vec(cx, cy, r, K, dist):
    """Sphere centre in the camera frame, in globe radii: the lookback's construction."""
    d = rays_px(np.column_stack([cx, cy]), K, dist)
    return d / np.sin(np.arctan(r / K[0, 0]))[:, None]


def to_pixels(n, C, K, dist):
    X = (n + C[:, None, :]).reshape(-1, 3)
    out = np.full((len(X), 2), np.nan)
    ok = np.isfinite(X).all(1)
    if ok.any():
        p, _ = cv2.projectPoints(X[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
        out[ok] = p.reshape(-1, 2)
    return out.reshape(n.shape[:2] + (2,))


def lift(px, C, K, dist):
    d = rays_px(px, K, dist)
    b = np.einsum("tnk,tk->tn", d, C)
    disc = b * b - np.einsum("tk,tk->t", C, C)[:, None] + 1.0
    hit = disc >= 0
    n = (b - np.sqrt(np.where(hit, disc, 0.0)))[..., None] * d - C[:, None, :]
    n[~hit] = np.nan
    return n


def batch_kabsch(P, Q, m):
    H = np.einsum("tni,tnj->tij", np.where(m[..., None], P, 0.0), np.where(m[..., None], Q, 0.0))
    U, _, Vt = np.linalg.svd(H)
    V = np.swapaxes(Vt, 1, 2)
    Ut = np.swapaxes(U, 1, 2)
    d = np.sign(np.linalg.det(V @ Ut))
    D = np.zeros_like(H)
    D[:, 0, 0] = 1.0
    D[:, 1, 1] = 1.0
    D[:, 2, 2] = d
    return V @ D @ Ut


def rotvec(R):
    a = np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1))
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1)
    s = 2 * np.sin(a)
    out = np.zeros_like(v)
    ok = np.abs(s) > 1e-12
    out[ok] = v[ok] / s[ok, None] * a[ok, None]
    return out


# ------------------------------------------------------------------ data
class Data:
    def __init__(self):
        z = np.load(PAIRS)
        self.meta = json.loads(PAIRS.with_suffix(".json").read_text(encoding="utf-8"))
        self.fps = float(self.meta["fps"])
        self.gap = int(self.meta["gap_frames"])
        self.K = np.array(self.meta["K"], np.float64)
        self.dist = np.array(self.meta["dist"], np.float64)
        self.f = float(self.K[0, 0])
        self.camera = self.meta.get("camera", "?")
        cap = cv2.VideoCapture(str(VIDEO))
        self.w, self.h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        self.P0 = z["pair0"].astype(np.float64)
        self.P1 = z["pair1"].astype(np.float64)
        self.dt = z["dt_s"]
        self.t_s = z["t_s"]
        self.ref = z["ref_frame"].astype(np.int64)
        self.cx = _fill(z["cx"])
        self.cy = _fill(z["cy"])
        self.r = _fill(z["radius"])
        self.alive = z["alive"]
        self.n = len(self.P0)
        self.valid = (self.ref >= 0) & (self.dt > 0)
        self.refi = np.where(self.ref >= 0, self.ref, 0)
        C = centre_vec(self.cx, self.cy, self.r, self.K, self.dist)
        self.px0 = np.full(self.P0.shape[:2] + (2,), np.nan)
        self.px1 = np.full_like(self.px0, np.nan)
        for s in _chunks(self.n):
            self.px0[s] = to_pixels(self.P0[s], C[self.refi[s]], self.K, self.dist)
            self.px1[s] = to_pixels(self.P1[s], C[s], self.K, self.dist)
        # Round trip: lifting the rebuilt pixels with the same camera must give the saved vectors.
        Q0, Q1 = self.relift()
        err = np.degrees(np.arccos(np.clip(np.concatenate([
            np.einsum("tnk,tnk->tn", Q0, self.P0).ravel(),
            np.einsum("tnk,tnk->tn", Q1, self.P1).ravel()]), -1, 1)))
        self.roundtrip_max_deg = float(np.nanmax(err))

    def relift(self, cx=None, cy=None, r=None, K=None, dist=None, aniso=None):
        """Pairs lifted with other per-frame centre and radius, or another camera.

        aniso = (ratio, long_axis_deg): pixels are taken to be stretched by
        `ratio` along that image direction. Every pixel, and the centre, is
        squeezed back about the principal point, keeping area, before the lift.
        """
        cx = self.cx if cx is None else cx
        cy = self.cy if cy is None else cy
        r = self.r if r is None else r
        K = self.K if K is None else K
        dist = self.dist if dist is None else dist
        px0, px1 = self.px0, self.px1
        if aniso is not None:
            M = _squeeze(*aniso)
            pp = K[:2, 2]
            px0 = (px0 - pp) @ M.T + pp
            px1 = (px1 - pp) @ M.T + pp
            c = (np.column_stack([cx, cy]) - pp) @ M.T + pp
            cx, cy = c[:, 0], c[:, 1]
        C = centre_vec(cx, cy, r, K, dist)
        P0 = np.full_like(self.P0, np.nan)
        P1 = np.full_like(self.P1, np.nan)
        for s in _chunks(self.n):
            P0[s] = lift(px0[s], C[self.refi[s]], K, dist)
            P1[s] = lift(px1[s], C[s], K, dist)
        return P0, P1


def _squeeze(ratio, long_deg):
    """Area-keeping map that turns an ellipse with this axis ratio and long axis into a circle."""
    t = np.radians(long_deg)
    u = np.array([np.cos(t), np.sin(t)])
    v = np.array([-np.sin(t), np.cos(t)])
    k = np.sqrt(ratio)
    return np.outer(u, u) / k + np.outer(v, v) * k


def _fill(x):
    x = np.asarray(x, np.float64).copy()
    bad = ~np.isfinite(x)
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def _chunks(n):
    return [slice(i, min(n, i + CHUNK)) for i in range(0, n, CHUNK)]


def smooth(x, frames):
    """Centred moving average, edges padded with the end values."""
    k = max(1, int(round(frames)))
    if k <= 1:
        return x.copy()
    pad = k // 2
    y = np.concatenate([np.full(pad, x[0]), x, np.full(k - 1 - pad, x[-1])])
    c = np.cumsum(np.concatenate([[0.0], y]))
    return (c[k:] - c[:-k]) / k


# ------------------------------------------------------------------ scoring
def total(angle_deg, D):
    """Turn integrated the same way as the pipeline: angle at frame 60, then the 2 s rates."""
    g = D.gap
    om = angle_deg / D.dt
    return float(angle_deg[g] + np.nansum(om[g + 1:]) / D.fps)


def cum_series(angle_deg, D):
    g = D.gap
    om = np.nan_to_num(angle_deg / D.dt)
    out = np.full(D.n, np.nan)
    out[g] = angle_deg[g]
    out[g + 1:] = angle_deg[g] + np.cumsum(om[g + 1:]) / D.fps
    return out


def score(P0, P1, D):
    """Three estimators of the integrated turn, plus off-axis statistics."""
    m = np.isfinite(P0).all(-1) & np.isfinite(P1).all(-1)
    use = D.valid & (m.sum(1) >= 3)
    P0z = np.where(m[..., None], P0, 0.0)
    P1z = np.where(m[..., None], P1, 0.0)
    rv = np.full((D.n, 3), np.nan)
    for s in _chunks(D.n):
        rv[s] = rotvec(batch_kabsch(P0z[s], P1z[s], m[s]))
    rv[~use] = np.nan
    g = D.gap
    mean = np.nanmean(rv[g:], axis=0)
    axis = mean / np.linalg.norm(mean)
    unsigned = np.degrees(np.linalg.norm(rv, axis=1))
    signed = np.degrees(rv @ axis)
    off = rv - (rv @ axis)[:, None] * axis
    off_deg = np.degrees(np.linalg.norm(off, axis=1))
    # One angle about the fixed axis: atan2(sum a.(p x q), sum p_perp . q_perp)
    num = np.einsum("tnk,k->tn", np.cross(P0z, P1z), axis).sum(1)
    pa = P0z @ axis
    qa = P1z @ axis
    den = (np.einsum("tnk,tnk->tn", P0z, P1z) - pa * qa).sum(1)
    fit = np.degrees(np.arctan2(num, den))
    fit[~use] = np.nan
    unsigned[~use] = np.nan
    signed[~use] = np.nan
    return {
        "series": {"unsigned": unsigned, "signed": signed, "axis_fit": fit},
        "rotvec": rv,
        "axis": axis,
        "unsigned_deg": total(unsigned, D),
        "signed_deg": total(signed, D),
        "axis_fit_deg": total(fit, D),
        "off_axis_median_deg": float(np.nanmedian(off_deg[g:])),
        "off_axis_p95_deg": float(np.nanpercentile(off_deg[g:], 95)),
        "axis_scatter_median_deg": float(np.nanmedian(np.degrees(np.arctan2(
            np.linalg.norm(off[g:], axis=1), np.abs(rv[g:] @ axis))))),
        "frames": int(use.sum()),
    }


def _row(label, s):
    return {
        "config": label,
        "unsigned_deg": s["unsigned_deg"],
        "signed_deg": s["signed_deg"],
        "axis_fit_deg": s["axis_fit_deg"],
        "off_axis_median_deg": s["off_axis_median_deg"],
        "off_axis_p95_deg": s["off_axis_p95_deg"],
        "axis": [float(x) for x in s["axis"]],
    }


def _print_table(title, rows):
    print(f"\n{title}")
    print(f"  {'config':<22} {'unsigned':>9} {'signed':>9} {'axis fit':>9} {'off-axis med':>13} {'p95':>6}")
    for r in rows:
        print(f"  {r['config']:<22} {r['unsigned_deg']:9.2f} {r['signed_deg']:9.2f} "
              f"{r['axis_fit_deg']:9.2f} {r['off_axis_median_deg']:13.3f} {r['off_axis_p95_deg']:6.3f}")


# ------------------------------------------------------------------ tests
def test_prediction(D):
    """Pipeline with three ways of predicting the next 2 s rotation."""
    rows, series = [], {}
    runs = [("advance", GATE_PX), ("window", GATE_PX), ("refit", GATE_PX)]
    for mode, gate in runs:
        t0 = time.perf_counter()
        angle, kept, ransac, missed = _pipeline(D, gate, AGREE, mode)
        tot = total(angle, D)
        rate_rms = float(np.sqrt(np.nanmean((angle[D.gap:] / D.dt[D.gap:] - 360.0 / PERIOD_S) ** 2)))
        rows.append({"mode": mode, "gate_px": gate, "agree": AGREE, "angle_deg": tot,
                     "error_deg": tot - 360.0, "rate_rms_deg_s": rate_rms, "kept": kept,
                     "ransac": ransac, "never_reached": missed,
                     "seconds": time.perf_counter() - t0})
        series[f"{mode} {gate:.0f}px"] = angle
        print(f"  {mode:<8} gate {gate:.0f}px  {tot:7.2f}°  ({tot - 360:+6.2f}°)  "
              f"rate rms {rate_rms:.4f} °/s  kept {kept}  ransac {ransac}  "
              f"never reached {missed}", flush=True)
    return rows, series


def _pipeline(D, gate_px, agree, mode, seed=0):
    rng = np.random.default_rng(seed)
    angle = np.full(D.n, np.nan)
    R = None
    dt_prev = 0.0
    kept = ransac = missed = 0
    for t in range(D.n):
        ok = np.isfinite(D.P0[t]).all(1) & np.isfinite(D.P1[t]).all(1)
        if ok.sum() < 3 or not np.isfinite(D.r[t]) or not D.dt[t] > 0:
            continue
        P, Q = D.P0[t, ok], D.P1[t, ok]
        thr = gate_px / D.r[t]
        if R is None:
            R = kabsch(P, Q)
        else:
            rate = rot_angle(R) / dt_prev
            step = (D.t_s[t] - D.t_s[t - 1]) if mode == "advance" else (D.dt[t] - dt_prev)
            pred = _advance(R, rate, float(step))
            inl = ang(Q, P @ pred.T) < thr
            if inl.mean() >= agree:
                R = kabsch(P[inl], Q[inl]) if mode == "refit" and inl.sum() >= 3 else pred
                kept += 1
            else:
                fitted, _best, _trials, reached = _ransac(P, Q, thr, agree, rng)
                ransac += 1
                missed += int(not reached)
                if fitted is not None:
                    R = fitted
        dt_prev = float(D.dt[t])
        angle[t] = np.degrees(rot_angle(R))
    return angle, kept, ransac, missed


def test_centre(D):
    rows = [_row("raw", score(D.P0, D.P1, D))]
    for sec in SMOOTH_S:
        k = sec * D.fps
        for what, kw in (("centre", dict(cx=smooth(D.cx, k), cy=smooth(D.cy, k))),
                         ("centre+radius", dict(cx=smooth(D.cx, k), cy=smooth(D.cy, k), r=smooth(D.r, k)))):
            rows.append(_row(f"{what} {sec:g} s", score(*D.relift(**kw), D)))
    const = lambda x: np.full_like(x, np.mean(x))  # noqa: E731
    rows.append(_row("centre whole turn", score(*D.relift(cx=const(D.cx), cy=const(D.cy)), D)))
    rows.append(_row("all whole turn", score(*D.relift(cx=const(D.cx), cy=const(D.cy), r=const(D.r)), D)))
    return rows


def test_off_axis(D, s):
    """Off-axis rotation per 2 s window against the centre and radius change over it."""
    rv, axis = s["rotvec"], s["axis"]
    e1 = np.cross(axis, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    g = D.gap
    sel = np.arange(D.n) >= g
    sel &= np.isfinite(rv).all(1)
    i, j = np.flatnonzero(sel), D.refi[sel]
    X = np.column_stack([D.cx[i] - D.cx[j], D.cy[i] - D.cy[j], D.r[i] - D.r[j], np.ones(len(i))])
    out = {"basis_e1": e1.tolist(), "basis_e2": e2.tolist(),
           "expected_deg_per_px": float(np.degrees(1.0 / np.mean(D.r))),
           "centre_change_px": {
               "median": float(np.median(np.hypot(X[:, 0], X[:, 1]))),
               "p95": float(np.percentile(np.hypot(X[:, 0], X[:, 1]), 95))}}
    resid = []
    for name, e in (("e1", e1), ("e2", e2), ("axis", axis)):
        y = np.degrees(rv[i] @ e)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        fit = X @ coef
        ss = float(np.sum((y - y.mean()) ** 2)) or 1.0
        out[name] = {"coef_deg_per_px": {"dcx": coef[0], "dcy": coef[1], "dr": coef[2]},
                     "intercept_deg": coef[3], "r2": 1.0 - float(np.sum((y - fit) ** 2)) / ss,
                     "std_deg": float(np.std(y)), "std_after_fit_deg": float(np.std(y - fit))}
        if name != "axis":
            resid.append(y - fit + coef[3])
    off_after = np.hypot(resid[0], resid[1])
    out["off_axis_median_after_fit_deg"] = float(np.median(off_after))
    return out


def test_radius(D):
    rows = []
    for k in RADIUS_SCALE:
        rows.append(_row(f"radius x{k:.2f}", score(*D.relift(r=D.r * k), D)) | {"scale": k})
    return rows


def test_camera(D):
    """Focal lengths scaled about the principal point, then three other camera models."""
    rows = []
    for k in FOCAL_SCALE:
        K = D.K.copy()
        K[0, 0] *= k
        K[1, 1] *= k
        rows.append(_row(f"focal x{k:.2f} ({K[0, 0]:.0f} px)", score(*D.relift(K=K), D)) | {"focal_scale": k})
    others = []
    x2 = _camera("calibrated-x2", D.w, D.h)
    others.append(_row(f"x2 mapping ({x2.K[0, 0]:.0f} px)", score(*D.relift(K=x2.K, dist=x2.dist), D)))
    others.append(_row("no distortion", score(*D.relift(dist=np.zeros(5)), D)))
    K = D.K.copy()
    K[0, 2], K[1, 2] = D.w / 2, D.h / 2
    others.append(_row("centre at image centre", score(*D.relift(K=K), D)))
    return rows, others


def _crossing(xs, ys, target=360.0):
    """x where the piecewise-linear y(x) crosses target, or None."""
    for a, b, ya, yb in zip(xs[:-1], xs[1:], ys[:-1], ys[1:]):
        if (ya - target) * (yb - target) <= 0 and ya != yb:
            return float(a + (target - ya) * (b - a) / (yb - ya))
    return None


def test_drift(D, series: dict):
    """Running angle minus the constant 360° line: straight line plus 1/turn and 2/turn."""
    truth = 360.0 / PERIOD_S
    g = D.gap
    t = D.t_s[g:]
    w = 2 * np.pi / PERIOD_S
    A = np.column_stack([np.ones_like(t), t, np.sin(w * t), np.cos(w * t), np.sin(2 * w * t), np.cos(2 * w * t)])
    out, curves = {}, {}
    for name, angle in series.items():
        c = cum_series(angle, D)[g:]
        e = c - truth * t
        ok = np.isfinite(e)
        coef, *_ = np.linalg.lstsq(A[ok], e[ok], rcond=None)
        fit = A @ coef
        rem = e - fit
        out[name] = {
            "end_error_deg": float(e[ok][-1]),
            "trend_deg_per_turn": float(coef[1] * PERIOD_S),
            "once_per_turn_amp_deg": float(np.hypot(coef[2], coef[3])),
            "once_per_turn_phase_deg": float(np.degrees(np.arctan2(coef[3], coef[2]))),
            "twice_per_turn_amp_deg": float(np.hypot(coef[4], coef[5])),
            "remainder_rms_deg": float(np.sqrt(np.nanmean(rem[ok] ** 2))),
            "max_abs_error_deg": float(np.nanmax(np.abs(e))),
        }
        curves[name] = (t, e, fit)
    return out, curves


RATE_BANDS = (  # (label, low Hz, high Hz); harmonics of the turn are fitted, not filtered
    ("26 s band (15-40 s)", 1 / 40.0, 1 / 15.0),
    ("slow (> 40 s, minus 1/2 per turn)", 0.0, 1 / 40.0),
    ("fast (< 15 s)", 1 / 15.0, np.inf),
)


def test_rate_budget(D, series: dict):
    """Split the variance of the 2 s rate error into bias, turn harmonics and frequency bands.

    The once- and twice-per-turn sinusoids are fitted by least squares and
    removed first. The rest is split by frequency with the FFT (Parseval), so
    the shares add up to the whole mean square.
    """
    truth = 360.0 / PERIOD_S
    g = D.gap
    t = D.t_s[g:]
    w = 2 * np.pi / PERIOD_S
    A = np.column_stack([np.sin(w * t), np.cos(w * t), np.sin(2 * w * t), np.cos(2 * w * t)])
    out = {}
    for name, angle in series.items():
        e = _fill(angle[g:] / D.dt[g:] - truth)
        bias = float(np.mean(e))
        x = e - bias
        coef, *_ = np.linalg.lstsq(A, x, rcond=None)
        h1 = A[:, :2] @ coef[:2]
        h2 = A[:, 2:] @ coef[2:]
        rest = x - h1 - h2
        F = np.fft.rfft(rest)
        f = np.fft.rfftfreq(len(rest), 1.0 / D.fps)
        p = np.abs(F) ** 2
        p[1:] *= 2
        if len(rest) % 2 == 0:
            p[-1] /= 2
        p /= len(rest) ** 2
        ms_total = float(np.mean(e ** 2))
        parts = {"bias": bias ** 2, "once per turn": float(np.mean(h1 ** 2)),
                 "twice per turn": float(np.mean(h2 ** 2))}
        for label, lo, hi in RATE_BANDS:
            parts[label] = float(p[(f >= lo) & (f < hi)].sum())
        out[name] = {
            "rms_deg_s": float(np.sqrt(ms_total)),
            "bias_deg_s": bias,
            "parts": {k: {"rms_deg_s": float(np.sqrt(v)), "share_pct": 100.0 * v / ms_total}
                      for k, v in parts.items()},
        }
    return out


def test_centre_motion(D):
    """How the tracked centre and radius move: spread, 2 s change and dominant period."""
    out = {}
    k = int(60 * D.fps)
    for name, x in (("cx", D.cx), ("cy", D.cy), ("radius", D.r)):
        x = x - x.mean()
        hp = x - smooth(x, k)
        F = np.abs(np.fft.rfft(hp * np.hanning(len(hp))))
        f = np.fft.rfftfreq(len(hp), 1.0 / D.fps)
        sel = (f > 1 / 120.0) & (f < 2.0)
        peak = float(1.0 / f[sel][np.argmax(F[sel])])
        out[name] = {"std_px": float(np.std(x)), "std_after_60s_highpass_px": float(np.std(hp)),
                     "dominant_period_s": peak}
    return out


# ------------------------------------------------------------------ plots
def _plot_drift(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    for k, (name, (t, e, fit)) in enumerate(curves.items()):
        ax.plot(t, e, color=f"C{k}", lw=0.8, label=name)
        ax.plot(t, fit, color=f"C{k}", lw=1.4, ls="--", alpha=0.8)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set(xlabel="seconds from the first frame", ylabel="running angle minus 360° line (°)",
           title="Drift against the constant rate (dashed: line + once/twice per turn)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_rate(D, series: dict, path, window_s=30.0):
    """2 s rate minus the constant truth, per frame and as a moving average."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    truth = 360.0 / PERIOD_S
    g = D.gap
    t = D.t_s[g:]
    fig, ax = plt.subplots(figsize=(11, 4.6), constrained_layout=True)
    for k, (name, angle) in enumerate(series.items()):
        e = angle[g:] / D.dt[g:] - truth
        ax.plot(t, e, color=f"C{k}", lw=0.3, alpha=0.35)
        ax.plot(t, smooth(_fill(e), window_s * D.fps), color=f"C{k}", lw=1.6,
                label=f"{name} ({window_s:g} s average)")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set(xlabel="seconds from the first frame", ylabel="2 s rate minus 0.775 °/s (°/s)",
           title="Rate error per frame (thin) and its moving average (thick)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_off_axis(D, s, off, path):
    """Each rotation component against the part the centre change predicts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rv, axis = s["rotvec"], s["axis"]
    e1, e2 = np.array(off["basis_e1"]), np.array(off["basis_e2"])
    g = D.gap
    sel = (np.arange(D.n) >= g) & np.isfinite(rv).all(1)
    i, j = np.flatnonzero(sel), D.refi[sel]
    X = np.column_stack([D.cx[i] - D.cx[j], D.cy[i] - D.cy[j], D.r[i] - D.r[j]])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), constrained_layout=True)
    for ax, (name, e, label) in zip(axes, (("e1", e1, "off-axis e1"), ("e2", e2, "off-axis e2"),
                                           ("axis", axis, "along the spin axis"))):
        y = np.degrees(rv[i] @ e)
        c = off[name]["coef_deg_per_px"]
        pred = X @ np.array([c["dcx"], c["dcy"], c["dr"]])
        ax.hexbin(pred - pred.mean(), y - y.mean(), gridsize=60, mincnt=1, cmap="viridis", bins="log")
        lim = np.percentile(np.abs(np.concatenate([pred - pred.mean(), y - y.mean()])), 99.5)
        ax.plot([-lim, lim], [-lim, lim], color="w", lw=1, ls="--")
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="predicted from centre change (°)",
               ylabel="measured, minus its mean (°)", title=f"{label}: R² {off[name]['r2']:.2f}")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_sweep(radius_rows, focal_rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, rows, key, label in ((axes[0], radius_rows, "scale", "radius scale"),
                                 (axes[1], focal_rows, "focal_scale", "focal length scale")):
        x = [r[key] for r in rows]
        for est, c in (("unsigned_deg", "C0"), ("signed_deg", "C1"), ("axis_fit_deg", "C2")):
            ax.plot(x, [r[est] for r in rows], "o-", color=c, label=est.replace("_deg", "").replace("_", " "))
        ax.axhline(360, color="0.3", ls="--", lw=1)
        ax.set(xlabel=label, ylabel="integrated turn (°)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main() -> int:
    skip_pipeline = "--skip-pipeline" in sys.argv[1:]
    t0 = time.perf_counter()
    D = Data()
    print(f"{PAIRS.name}: {D.n} frames, {D.w}x{D.h}, camera {D.camera}, "
          f"f ({D.K[0, 0]:.1f}, {D.K[1, 1]:.1f}), c ({D.K[0, 2]:.1f}, {D.K[1, 2]:.1f}), "
          f"dist {np.round(D.dist, 4).tolist()}, radius {np.mean(D.r):.1f} px, "
          f"gate {GATE_PX:g} px, agreement {AGREE:.0%}", flush=True)
    print(f"  round trip pixels -> vectors: max {D.roundtrip_max_deg:.2e}°  "
          f"(load {time.perf_counter() - t0:.1f} s)", flush=True)
    report = {"pairs": PAIRS.name, "ground_truth_deg": 360.0, "period_s": PERIOD_S,
              "frame_size": [D.w, D.h], "camera": D.camera, "K": D.K.tolist(),
              "dist": D.dist.tolist(), "roundtrip_max_deg": D.roundtrip_max_deg,
              "gate_px": GATE_PX, "agree": AGREE, "mean_radius_px": float(np.mean(D.r)),
              "alive_median": float(np.median(D.alive[D.gap:]))}

    raw = score(D.P0, D.P1, D)
    report["raw"] = _row("raw", raw) | {
        "axis_scatter_median_deg": raw["axis_scatter_median_deg"], "frames": raw["frames"]}
    series = {"unsigned (plain Kabsch)": raw["series"]["unsigned"],
              "axis fit": raw["series"]["axis_fit"]}

    if not skip_pipeline:
        print(f"\nprediction, agreement {AGREE:.0%}", flush=True)
        rows, pseries = test_prediction(D)
        report["prediction"] = rows
        for mode in ("advance", "window", "refit"):
            key = f"{mode} {GATE_PX:.0f}px"
            series[f"pipeline {key}"] = pseries[key]

    rows = test_centre(D)
    _print_table("centre and radius smoothing", rows)
    report["centre"] = rows

    off = test_off_axis(D, raw)
    report["off_axis"] = off
    print("\nrotation components vs centre change over the 2 s window")
    print(f"  centre change: median {off['centre_change_px']['median']:.2f} px, "
          f"p95 {off['centre_change_px']['p95']:.2f} px;  1 px at the mean radius is "
          f"{off['expected_deg_per_px']:.3f}°")
    for name in ("e1", "e2", "axis"):
        o = off[name]
        c = o["coef_deg_per_px"]
        print(f"  {name:<5} R² {o['r2']:.3f}  std {o['std_deg']:.3f}° -> {o['std_after_fit_deg']:.3f}°  "
              f"dcx {c['dcx']:+.3f}  dcy {c['dcy']:+.3f}  dr {c['dr']:+.3f} °/px")
    print(f"  off-axis median {raw['off_axis_median_deg']:.3f}° -> "
          f"{off['off_axis_median_after_fit_deg']:.3f}° after removing the centre fit")

    rrows = test_radius(D)
    _print_table("radius scale", rrows)
    frows, others = test_camera(D)
    _print_table("focal length scale", frows)
    _print_table("other camera models", others)
    report["radius"] = rrows
    report["focal"] = frows
    report["camera_models"] = others
    report["radius_scale_for_360"] = {
        est: _crossing([r["scale"] for r in rrows], [r[est] for r in rrows])
        for est in ("unsigned_deg", "signed_deg", "axis_fit_deg")}
    report["focal_scale_for_360"] = {
        est: _crossing([r["focal_scale"] for r in frows], [r[est] for r in frows])
        for est in ("unsigned_deg", "signed_deg", "axis_fit_deg")}
    print("\nradius scale that gives 360°:",
          {k: (None if v is None else round(v, 4)) for k, v in report["radius_scale_for_360"].items()})
    print("focal scale that gives 360°:",
          {k: (None if v is None else round(v, 4)) for k, v in report["focal_scale_for_360"].items()})

    drift, curves = test_drift(D, series)
    report["drift"] = drift
    truth = 360.0 / PERIOD_S
    report["rate_error"] = {}
    for name, angle in series.items():
        e = angle[D.gap:] / D.dt[D.gap:] - truth
        report["rate_error"][name] = {"mean_deg_s": float(np.nanmean(e)),
                                      "rms_deg_s": float(np.sqrt(np.nanmean(e ** 2))),
                                      "std_deg_s": float(np.nanstd(e))}
    print("\ndrift against the constant 360° line, and 2 s rate error")
    print(f"  {'series':<26} {'end':>7} {'trend/turn':>10} {'1/turn':>7} {'2/turn':>7} {'rest rms':>8} "
          f"{'rate bias':>9} {'rate rms':>8}")
    for name, d in drift.items():
        r = report["rate_error"][name]
        print(f"  {name:<26} {d['end_error_deg']:+7.2f} {d['trend_deg_per_turn']:+10.2f} "
              f"{d['once_per_turn_amp_deg']:7.2f} {d['twice_per_turn_amp_deg']:7.2f} "
              f"{d['remainder_rms_deg']:8.2f} {r['mean_deg_s']:+9.4f} {r['rms_deg_s']:8.4f}")

    budget = test_rate_budget(D, {k: v for k, v in series.items()
                                  if k in ("unsigned (plain Kabsch)", "axis fit")})
    report["rate_budget"] = budget
    print("\n2 s rate error budget (rms °/s and share of the mean square)")
    for name, b in budget.items():
        print(f"  {name}: total {b['rms_deg_s']:.4f} °/s")
        for part, v in b["parts"].items():
            print(f"    {part:<36} {v['rms_deg_s']:.4f}  {v['share_pct']:5.1f}%")
    motion = test_centre_motion(D)
    report["centre_motion"] = motion
    print("\ncentre motion")
    for name, m in motion.items():
        print(f"  {name:<7} std {m['std_px']:.2f} px, after 60 s high-pass {m['std_after_60s_highpass_px']:.2f} px, "
              f"dominant period {m['dominant_period_s']:.1f} s")

    OUT.mkdir(parents=True, exist_ok=True)
    figs = {
        "drift": OUT / f"{STEM}_drift.png",
        "sweep": OUT / f"{STEM}_radius_focal.png",
        "rate": OUT / f"{STEM}_rate.png",
        "off_axis": OUT / f"{STEM}_off_axis.png",
    }
    _plot_drift(curves, figs["drift"])
    _plot_sweep(rrows, frows, figs["sweep"])
    _plot_rate(D, {k: v for k, v in series.items() if k in ("unsigned (plain Kabsch)", "axis fit")}, figs["rate"])
    _plot_off_axis(D, raw, off, figs["off_axis"])
    out_json = OUT / f"{STEM}_diagnostics.json"
    out_json.write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    print(f"\nwrote {out_json}")
    for f in figs.values():
        print(f"wrote {f}")
    print(f"total {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
