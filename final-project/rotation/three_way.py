#!/usr/bin/env python3
"""Mean NCC and implied-period error for three KLT schedules on one full turn.

The turn is the first similarity return, split into 16 slices, the same cut
as period_check. Every-frame KLT and 2 s KLT each start fresh on a slice and
are scored from the slice's first frame to its last. The 2 s lookback runs
continuously: a slice's angle is the sum of its per-frame rates, and its NCC
is the mean match of the 2 s pairs those rates were fit to.

The disc comes from AOTracker on every frame. From final-project/:

    C:\\Users\\Admin\\miniconda3\\python.exe -m rotation.three_way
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

from rotation.lookback import (  # noqa: E402
    GAP_S,
    N_POINTS,
    OUT as LOOKBACK_OUT,
    PERIOD_S,
    PREFETCH,
    VIDEO,
    _corners,
    _decode,
    _flow_from,
    _globe_fast,
    _inside,
    _omega,
)
from rotation.compare_trackers import KLT, PATCH, evaluate  # noqa: E402
from rotation.time_budget import FOCAL, AOTracker, Calib  # noqa: E402

N_EPISODES = 16
OUT = LOOKBACK_OUT.parent / "period"
METHODS = (
    ("every", "KLT, every frame"),
    ("steps", "KLT, 2 s steps"),
    ("lookback", "KLT, every frame, 2 s lookback"),
)


def _sample_frames(f0: int, f1: int, gap_s: float, fps: float) -> list[int]:
    step = gap_s * fps
    n = int(np.floor((f1 - f0) / step))
    idxs = []
    for k in range(n + 1):
        j = f0 + int(round(k * step))
        if j > f1:
            break
        if not idxs or idxs[-1] != j:
            idxs.append(j)
    if not idxs:
        idxs = [f0]
    if idxs[-1] != f1:
        idxs.append(f1)
    return idxs


def _owner(edges: np.ndarray, t: int) -> int:
    """Slice that ends at this frame, when the frame is a shared boundary."""
    e = int(np.searchsorted(edges, t, side="left") - 1)
    return 0 if e < 0 else min(e, N_EPISODES - 1)


def _mean_ncc(img0: np.ndarray, pts0: np.ndarray, img1: np.ndarray, pts1: np.ndarray) -> float:
    """Mean NCC of 21x21 patches. Bilinear sample, same formula as compare_trackers.ncc."""
    if len(pts0) == 0:
        return float("nan")
    r = PATCH // 2
    gy, gx = np.mgrid[-r:r + 1, -r:r + 1]

    def patches(img, pts):
        h, w = img.shape
        x = pts[:, 0].astype(np.float64)[:, None, None] + gx
        y = pts[:, 1].astype(np.float64)[:, None, None] + gy
        x0 = np.floor(x).astype(np.int32)
        y0 = np.floor(y).astype(np.int32)
        wx = (x - x0).astype(np.float32)
        wy = (y - y0).astype(np.float32)
        x0 = np.clip(x0, 0, w - 2)
        y0 = np.clip(y0, 0, h - 2)
        x1 = x0 + 1
        y1 = y0 + 1
        ia = img[y0, x0].astype(np.float32)
        ib = img[y0, x1].astype(np.float32)
        ic = img[y1, x0].astype(np.float32)
        id_ = img[y1, x1].astype(np.float32)
        top = ia * (1 - wx) + ib * wx
        bot = ic * (1 - wx) + id_ * wx
        return top * (1 - wy) + bot * wy

    a = patches(img0, np.asarray(pts0, np.float64))
    b = patches(img1, np.asarray(pts1, np.float64))
    a = a - a.mean(axis=(1, 2), keepdims=True)
    b = b - b.mean(axis=(1, 2), keepdims=True)
    num = (a * b).sum(axis=(1, 2))
    den = np.sqrt((a * a).sum(axis=(1, 2)) * (b * b).sum(axis=(1, 2))) + 1e-9
    return float((num / den).mean())


def _endpoint(p0, p1, grey0, grey1, g0, g1, t0, t1, calib) -> dict:
    tracks = np.stack([np.asarray(p0, np.float64), np.asarray(p1, np.float64)], axis=1)
    _, _, ev = evaluate(tracks, [grey0, grey1], [g0, g1], calib, [t0, t1], np.random.default_rng(0))
    last = ev[-1]
    dt = t1 - t0
    omega = last.get("omega_deg_s")
    angle = None if omega is None or dt <= 0 else float(omega * dt)
    return {"angle_deg": angle, "ncc": last.get("ncc"), "alive": last.get("alive"),
            "total": last.get("total"), "inlier_ratio": last.get("inlier_ratio")}


def _summarise(period_s: float, rows: list[dict]) -> dict:
    out = {}
    for key, name in METHODS:
        angles = [r[key]["angle_deg"] for r in rows if r.get(key) and r[key].get("angle_deg") is not None]
        nccs = [r[key]["ncc"] for r in rows if r.get(key) and r[key].get("ncc") is not None]
        total = float(np.sum(angles)) if angles else None
        implied = None if not total else 360.0 * period_s / total
        out[key] = {
            "name": name,
            "angle_deg": total,
            "angle_error_deg": None if total is None else total - 360.0,
            "period_s": implied,
            "period_error_pct": None if implied is None else 100.0 * (implied - period_s) / period_s,
            "ncc_mean": float(np.mean(nccs)) if nccs else None,
            "n_episodes": len(angles),
        }
    return out


def _save_plot(summary: dict, period_s: float, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"every": "C1", "steps": "C0", "lookback": "C3"}
    fig, ax = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
    for key, name in METHODS:
        s = summary[key]
        ax.scatter(s["ncc_mean"], s["period_error_pct"], s=120, color=colours[key],
                   label=name, zorder=3, edgecolors="0.15", linewidths=0.6)
    ax.axhline(0, color="0.45", lw=0.8)
    ax.set(xlabel="mean NCC",
           ylabel=f"period error (%)\n(implied − {period_s:.1f} s) / {period_s:.1f} s")
    ax.set_title(f"Three KLT schedules on the {period_s:.1f} s turn")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(limit: int | None = None) -> int:
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        print(f"cannot open {VIDEO}", flush=True)
        return 1
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_turn = int(round(PERIOD_S * fps)) + 1
    f_end = n_turn - 1
    n_cap = min(n_video, n_turn if limit is None else limit)
    gap = max(1, int(round(GAP_S * fps)))
    nslots = gap + 1
    edges = np.linspace(0, f_end, N_EPISODES + 1).round().astype(int)
    grids = [_sample_frames(int(a), int(b), GAP_S, fps) for a, b in zip(edges[:-1], edges[1:])]
    calib = Calib(np.array([[FOCAL, 0, width / 2], [0, FOCAL, height / 2], [0, 0, 1.0]]))
    print(f"{VIDEO.name}  {n_cap} frames at {fps:.3f} fps  "
          f"{N_EPISODES} slices of the {PERIOD_S:.1f}s turn  cores {_CORES}", flush=True)

    frames = Queue(maxsize=PREFETCH)
    threading.Thread(target=_decode, args=(cap, frames, n_cap), daemon=True).start()

    xy = np.full((N_POINTS, 2), np.nan, np.float32)
    hist = np.full((N_POINTS, nslots, 2), np.nan, np.float32)
    birth = np.full(N_POINTS, -1, np.int32)
    used = np.zeros(N_POINTS, bool)
    ring_grey: list = [None] * nslots
    ring_globe: list = [None] * nslots
    tracker = AOTracker()

    look_angle = np.zeros(N_EPISODES)
    look_ncc_sum = np.zeros(N_EPISODES)
    look_ncc_n = np.zeros(N_EPISODES, np.int32)
    rows: list[dict | None] = [None] * N_EPISODES
    ep = None
    t_run = time.perf_counter()
    done = 0

    while done < n_cap:
        image = frames.get()
        if image is None:
            break
        t = done
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask, ell = tracker.update(image)
        globe = _globe_fast(ell, mask, image, calib)
        now = t % nslots

        if ep is not None and t != ep["a"]:
            ep["every"].feed(grey)
            if t in ep["grid"]:
                ep["steps"].feed(grey)

        if t == 0 and globe is not None:
            found = _corners(grey, globe, N_POINTS, np.empty((0, 2)))
            take = min(len(found), N_POINTS)
            used[:take] = True
            birth[:take] = 0
            xy[:take] = found[:take]
            hist[:take, 0] = found[:take]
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
            if young.any():
                prev = (t - 1) % nslots
                _flow_from(xy, hist, ok_all, np.flatnonzero(young),
                           ring_grey[prev], grey, prev, now)
            finite = ok_all & np.all(np.isfinite(xy), axis=1)
            inside = np.zeros(N_POINTS, bool)
            inside[finite] = _inside(xy[finite], globe)
            in_fit = eligible & finite & inside
            ref_globe = ring_globe[ref_slot]
            n_fit = int(in_fit.sum())
            e = _owner(edges, t)
            if ref_globe is not None and n_fit >= 3:
                sel = np.flatnonzero(in_fit)
                ang, _n_good, _inl = _omega(
                    hist[sel, ref_slot].astype(np.float64), xy[sel].astype(np.float64),
                    ref_globe, globe, calib, np.random.default_rng(t),
                )
                dt = (t - ref) / fps
                if ang is not None and dt > 0:
                    if t == gap:
                        look_angle[e] += ang
                    elif t > gap:
                        look_angle[e] += ang / dt * (1.0 / fps)
                    if t >= gap:
                        look_ncc_sum[e] += _mean_ncc(
                            ring_grey[ref_slot], hist[sel, ref_slot], grey, xy[sel])
                        look_ncc_n[e] += 1
            retire = ((used & ~finite) | (used & finite & ~inside)) & used
            n_new = int(retire.sum())
            used[retire] = False
            birth[retire] = -1
            found = _corners(grey, globe, n_new, xy[used])
            free = np.flatnonzero(~used)
            take = min(len(found), len(free))
            if take:
                dest = free[:take]
                used[dest] = True
                birth[dest] = t
                xy[dest] = found[:take]
                hist[dest, now] = found[:take]

        if ep is not None and t == ep["b"]:
            row = {"index": ep["i"], "t0_s": ep["a"] / fps, "t1_s": ep["b"] / fps}
            if globe is None or ep["globe0"] is None:
                row["ok"] = False
                row["error"] = "globe fit missing at an endpoint"
            else:
                row["every"] = _endpoint(
                    ep["every_p0"], ep["every"].positions(), ep["grey0"], grey,
                    ep["globe0"], globe, ep["a"] / fps, t / fps, calib)
                row["steps"] = _endpoint(
                    ep["steps_p0"], ep["steps"].positions(), ep["grey0"], grey,
                    ep["globe0"], globe, ep["a"] / fps, t / fps, calib)
                n = int(look_ncc_n[ep["i"]])
                row["lookback"] = {
                    "angle_deg": float(look_angle[ep["i"]]),
                    "ncc": None if n == 0 else float(look_ncc_sum[ep["i"]] / n),
                }
                row["ok"] = all(row[k].get("angle_deg") is not None for k, _ in METHODS)
            rows[ep["i"]] = row
            bits = []
            for key, _name in METHODS:
                got = row.get(key) or {}
                ang = got.get("angle_deg")
                ncc_v = got.get("ncc")
                bits.append(f"{key} {ang if ang is not None else float('nan'):.2f}°/"
                            f"{ncc_v if ncc_v is not None else float('nan'):.2f}")
            print(f"  slice {ep['i'] + 1}/{N_EPISODES}: " + "  ".join(bits), flush=True)
            ep = None

        if ep is None and t in set(int(x) for x in edges[:-1]) and globe is not None and t < f_end:
            i = int(np.where(edges[:-1] == t)[0][0])
            if int(edges[i + 1]) < n_cap or (limit is None and int(edges[i + 1]) == f_end):
                every = KLT(grey, globe)
                steps = KLT(grey, globe)
                ep = {
                    "i": i, "a": int(edges[i]), "b": int(edges[i + 1]),
                    "grid": set(grids[i]),
                    "every": every, "steps": steps,
                    "every_p0": every.positions(), "steps_p0": steps.positions(),
                    "grey0": grey, "globe0": globe,
                }

        ring_grey[now] = grey
        ring_globe[now] = globe
        done = t + 1
        if done % 300 == 0 or done == n_cap:
            elapsed = time.perf_counter() - t_run
            print(f"  frame {done}/{n_cap}  {1000 * elapsed / done:.1f} ms/frame", flush=True)

    scored = [r for r in rows if r is not None]
    if len(scored) < N_EPISODES:
        print(f"scored {len(scored)}/{N_EPISODES} slices; not writing the comparison", flush=True)
        return 1
    summary = _summarise(PERIOD_S, scored)
    for key, _name in METHODS:
        s = summary[key]
        print(f"{s['name']}: sum {s['angle_deg']:.2f}°  "
              f"error {s['angle_error_deg']:+.2f}° ({s['period_error_pct']:+.2f}% of the period)  "
              f"implied period {s['period_s']:.2f}s  mean NCC {s['ncc_mean']:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {
        "video": VIDEO.name,
        "similarity_period_s": PERIOD_S,
        "fps": fps,
        "focal_px": FOCAL,
        "focal_assumed": True,
        "globe": "AOTracker ellipse",
        "n_episodes": N_EPISODES,
        "ncc_window": {
            "every": "slice start to slice end",
            "steps": "slice start to slice end, positions stepped every 2 s",
            "lookback": "each 2 s pair, averaged over the slice",
        },
        "summary": summary,
        "episodes": scored,
    }
    path = OUT / f"{VIDEO.stem}_three_way.json"
    plot = OUT / f"{VIDEO.stem}_three_way.png"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    _save_plot(summary, PERIOD_S, plot)
    elapsed = time.perf_counter() - t_run
    print(f"wrote {path}  ({elapsed / 60:.1f} min)", flush=True)
    return 0


def main() -> int:
    limit = None
    args = sys.argv[1:]
    if "--limit" in args:
        limit = int(args[args.index("--limit") + 1])
    return run(limit)


if __name__ == "__main__":
    sys.exit(main())
