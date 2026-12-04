#!/usr/bin/env python3
"""Kabsch on chunk 1 with all, half, quarter and eighth of the tracks.

Same tracks as the time budget: AOTracker, sphere centre, KLT against frame 0.
The full set is the reference. Smaller sets are nested prefixes of one shuffle
per frame. Each R is scored on every track, not only the points that fitted it.

From final-project/:

    python -m rotation.kabsch_points
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from rotation.time_budget import FOCAL, VIDEO, AOTracker, Calib, _globe, _ms, _start_klt
from rotation.compare_trackers import RANSAC_PX, ang, lift, ransac_rotation, rays, rot_angle

OUT = Path(__file__).resolve().parent / "out" / "time_budget"
CHUNK_S = 5.0
START_S = 10.0
FRACTIONS = (("all", 1), ("half", 2), ("quarter", 4), ("eighth", 8))


def _axis(R: np.ndarray):
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], np.float64)
    n = np.linalg.norm(ax)
    if n < 1e-12:
        return None
    return ax / n


def _score(R, P, Q, radius, thr):
    res = ang(Q, P @ R.T)
    return {
        "omega_deg_s": None,  # filled by caller
        "median_res_px": float(np.median(res) * radius),
        "inlier_frac": float(np.mean(res < thr)),
        "R": R,
    }


def collect(video: Path):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"cannot open {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(round(CHUNK_S * fps))
    calib = Calib(np.array([[FOCAL, 0, width / 2], [0, FOCAL, height / 2], [0, 0, 1.0]]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(START_S * fps)))
    tracker = AOTracker()
    klt = None
    p_ref = n_ref = g0 = None
    frames = []
    for i in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask, _ = tracker.update(frame)
        globe, _ = _globe(mask, frame, calib)
        if i == 0:
            klt, _ = _start_klt(grey, globe)
            if klt is None or globe is None:
                sys.exit("no tracks on the first frame")
            p_ref = klt.positions().copy()
            g0 = globe
            n_ref = lift(p_ref, globe, calib)
            print(f"frame 0: {len(p_ref)} corners, radius {globe.radius_px:.1f} px", flush=True)
            continue
        klt.feed(grey)
        if globe is None:
            continue
        pk = klt.positions()
        nk = lift(pk, globe, calib)
        good = np.all(np.isfinite(n_ref), axis=1) & np.all(np.isfinite(nk), axis=1)
        if int(good.sum()) < 8 or g0.radius_px <= 1:
            continue
        dk = rays(np.nan_to_num(pk), calib)
        w = np.clip(-np.sum(np.nan_to_num(nk) * dk, axis=1), 0.05, 1.0)
        P = np.ascontiguousarray(n_ref[good])
        Q = np.ascontiguousarray(nk[good])
        frames.append({
            "i": i,
            "t": i / fps,
            "P": P,
            "Q": Q,
            "w": np.ascontiguousarray(w[good]),
            "perm": np.random.default_rng(1000 + i).permutation(len(P)),
            "thr": RANSAC_PX / g0.radius_px,
            "radius": g0.radius_px,
        })
        if i % 30 == 0:
            print(f"frame {i}: {len(P)} live tracks", flush=True)
    cap.release()
    return frames


def fit_all(frames):
    # One untimed solve so the first measured call is not paying for import warmup.
    f0 = frames[0]
    ransac_rotation(f0["P"], f0["Q"], f0["w"], f0["thr"], np.random.default_rng(0))
    rows = []
    for fr in frames:
        n = len(fr["P"])
        fits = {}
        for name, den in FRACTIONS:
            m = n if den == 1 else n // den
            if m < 3:
                continue
            sel = fr["perm"][:m]
            rng = np.random.default_rng(10_000 + fr["i"])
            t0 = time.perf_counter()
            fit = ransac_rotation(fr["P"][sel], fr["Q"][sel], fr["w"][sel], fr["thr"], rng)
            ms = _ms(t0)
            if fit is None:
                rows.append({"frame": fr["i"], "t_s": fr["t"], "subset": name, "n_fit": m,
                             "n_all": n, "ms": ms, "ok": 0})
                continue
            R, inl, res = fit
            fits[name] = R
            rows.append({
                "frame": fr["i"],
                "t_s": round(fr["t"], 4),
                "subset": name,
                "n_fit": m,
                "n_all": n,
                "ms": ms,
                "ok": 1,
                "own_inlier_frac": float(inl.mean()),
                "own_median_res_px": float(np.median(res[inl]) * fr["radius"]) if inl.any() else None,
                "R": R,
            })
        R_all = fits.get("all")
        if R_all is None:
            continue
        ax_all = _axis(R_all)
        for row in rows:
            if row["frame"] != fr["i"] or row.get("R") is None or "heldout_res_px" in row:
                continue
            R = row.pop("R")
            res = ang(fr["Q"], fr["P"] @ R.T)
            row["heldout_res_px"] = float(np.median(res) * fr["radius"])
            row["heldout_inlier_frac"] = float(np.mean(res < fr["thr"]))
            row["omega_deg_s"] = float(np.degrees(rot_angle(R)) / fr["t"])
            dR = rot_angle(R_all.T @ R)
            row["rot_err_deg"] = float(np.degrees(dR))
            ax = _axis(R)
            if ax is None or ax_all is None:
                row["axis_err_deg"] = None
            else:
                c = abs(float(np.dot(ax, ax_all)))
                row["axis_err_deg"] = float(np.degrees(np.arccos(np.clip(c, 0, 1))))
        # full-set omega for the rows that popped R already; set reference omega
        w_all = float(np.degrees(rot_angle(R_all)) / fr["t"])
        for row in rows:
            if row["frame"] == fr["i"] and row.get("ok") == 1 and "omega_err_deg_s" not in row:
                row["omega_err_deg_s"] = abs(row.get("omega_deg_s", w_all) - w_all)
                row["omega_full_deg_s"] = w_all
    for row in rows:
        row.pop("R", None)
    return rows


def summarise(rows):
    print(f"\n{'subset':<10} {'n':>6} {'ms':>8} {'rot err':>10} {'|dw|':>10} {'res px':>8} {'inl':>6}")
    for name, _ in FRACTIONS:
        sub = [r for r in rows if r["subset"] == name and r["ok"] == 1]
        late = [r for r in sub if r["t_s"] >= 3.0]
        def med(group, key):
            v = [r[key] for r in group if r.get(key) is not None]
            return float(np.median(v)) if v else float("nan")
        print(f"{name:<10} {med(sub,'n_fit'):6.0f} {med(sub,'ms'):8.2f} "
              f"{med(late,'rot_err_deg'):10.3f} {med(late,'omega_err_deg_s'):10.4f} "
              f"{med(late,'heldout_res_px'):8.3f} {med(late,'heldout_inlier_frac'):6.3f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = collect(VIDEO)
    print(f"{len(frames)} frames with tracks", flush=True)
    rows = fit_all(frames)
    path = OUT / "kabsch_points.csv"
    fields = ["frame", "t_s", "subset", "n_fit", "n_all", "ms", "ok",
              "own_inlier_frac", "own_median_res_px", "heldout_res_px",
              "heldout_inlier_frac", "omega_deg_s", "omega_full_deg_s",
              "omega_err_deg_s", "rot_err_deg", "axis_err_deg"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summarise(rows)
    print(path)


if __name__ == "__main__":
    main()
