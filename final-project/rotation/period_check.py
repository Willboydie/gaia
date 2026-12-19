#!/usr/bin/env python3
"""Rotation period from frame-0 similarity, then KLT on 16 slices of that turn.

Step 1. For each video, segment the globe once a second and follow the centre
in between, so swing does not look like a texture change. Every frame is
warped onto the same disc and compared with frame 0 by normalised
cross-correlation of the high-pass texture inside the inner 70 % of the disc.
A spike is one full rotation: the same face is back.

Step 2. The frames from 0 to that spike are split into 16 equal episodes.
KLT with 2 s steps runs on each episode, the same way as compare_trackers.py.
The angles should add up to 360 degrees, and 360 / (total angle / T) should
match the period from step 1.

From final-project/:

    python -m rotation.period_check full_rotation.mp4        # -> out/period/full_rotation_*
    python -m rotation.period_check orange_floor6_full.mp4
    python -m rotation.period_check --compare full_rotation.mp4   # Appendix A (fig:t3-interval)

With no video named it runs both and writes one combined similarity.png and summary.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from rotation.time_budget import Calib  # installs the pure-Python ao_position.main first
from rotation.compare_trackers import INNER, KLT, evaluate, fit_globe

ROOT = Path(__file__).resolve().parent.parent
VIDEOS = ROOT.parent / "videos"
OUT = Path(__file__).resolve().parent / "out" / "period"
FOCAL = 800.0
STEP_S = 1.0
OUT_R = 160
HP_SIGMA = 8.0
N_EPISODES = 16
KLT_GAP_S = 2.0
# Compared on one pass, finest step first. None is every video frame.
INTERVALS = (
    ("every", None, "KLT, every frame"),
    ("g025", 0.25, "KLT, 0.25 s steps"),
    ("g05", 0.5, "KLT, 0.5 s steps"),
    ("g1", 1.0, "KLT, 1 s steps"),
    ("steps", 2.0, "KLT, 2 s steps"),
    ("gap4", 4.0, "KLT, 4 s steps"),
)
# A return has to stand above the floor left once the surface has moved away.
# The floor on these clips is about 0. A true spike can peak near 0.3 rather
# than 1, because the lighting has changed by the time the face comes back.
PEAK_NCC = 0.20
PEAK_PROM = 0.15

NAMES = [
    "full_rotation.mp4",
    "orange_floor6_full.mp4",
]


def calib_for(w: int, h: int) -> Calib:
    return Calib(np.array([[FOCAL, 0, w / 2], [0, FOCAL, h / 2], [0, 0, 1.0]]))


def disc_mask() -> np.ndarray:
    yy, xx = np.mgrid[0:2 * OUT_R, 0:2 * OUT_R]
    return (xx - OUT_R) ** 2 + (yy - OUT_R) ** 2 <= (INNER * OUT_R) ** 2


def sample_disc(grey: np.ndarray, centre, radius: float) -> np.ndarray:
    scale = OUT_R / float(radius)
    cx, cy = float(centre[0]), float(centre[1])
    M = np.array([[scale, 0, OUT_R - scale * cx],
                  [0, scale, OUT_R - scale * cy]], np.float32)
    return cv2.warpAffine(grey, M, (2 * OUT_R, 2 * OUT_R), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def highpass(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float32)
    return f - cv2.GaussianBlur(f, (0, 0), HP_SIGMA)


def masked_ncc(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    a = a[m].astype(np.float64)
    b = b[m].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    return float((a @ b) / (np.sqrt((a @ a) * (b @ b)) + 1e-12))


def globe_knots(path: Path, step_s: float):
    """Centre and radius once a second. Segmentation is the slow part."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    step = max(1, int(round(step_s * fps)))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    calib = calib_for(w, h)
    knots = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            try:
                g = fit_globe(frame, calib)
            except RuntimeError as e:
                print(f"  frame {i}: {e}", flush=True)
            else:
                knots.append((i, float(g.centre_px[0]), float(g.centre_px[1]), float(g.radius_px)))
                print(f"  frame {i}: centre ({g.centre_px[0]:.1f}, {g.centre_px[1]:.1f}), "
                      f"r {g.radius_px:.1f}", flush=True)
        i += 1
    cap.release()
    if not knots:
        raise RuntimeError(f"no globe fit in {path.name}")
    return np.array(knots, np.float64), fps, i, calib


def smooth_knots(knots: np.ndarray, sigma_s: float = 4.0) -> np.ndarray:
    """The silhouette fit jitters by several pixels from second to second.

    A real swing would be smooth. Reject outliers against a short median, then
    low-pass. Speckle correlation dies after a 2–3 px shift, so this jitter
    would hide a real return to frame 0.
    """
    out = knots.copy()
    for col in (1, 2, 3):
        x = out[:, col].copy()
        med = np.array([np.median(x[max(0, i - 4):i + 5]) for i in range(len(x))])
        scale = float(np.median(np.abs(x - med))) + 1e-6
        bad = np.abs(x - med) > max(8 * scale, 6.0)
        x[bad] = np.nan
        idx = np.arange(len(x))
        good = np.isfinite(x)
        x = np.interp(idx, idx[good], x[good])
        rad = int(np.ceil(3 * sigma_s))
        t = np.arange(-rad, rad + 1)
        ker = np.exp(-0.5 * (t / sigma_s) ** 2)
        ker /= ker.sum()
        out[:, col] = np.convolve(np.pad(x, rad, mode="edge"), ker, mode="valid")
    return out


def centre_at(knots: np.ndarray, i: int) -> np.ndarray:
    fs = knots[:, 0]
    if i <= fs[0]:
        return knots[0, 1:]
    if i >= fs[-1]:
        return knots[-1, 1:]
    k = int(np.searchsorted(fs, i))
    f0, f1 = fs[k - 1], fs[k]
    a = (i - f0) / (f1 - f0)
    return (1 - a) * knots[k - 1, 1:] + a * knots[k, 1:]


def similarity_curve(path: Path, knots: np.ndarray, fps: float, n_frames: int, calib: Calib):
    cap = cv2.VideoCapture(str(path))
    mask = disc_mask()
    ok, frame0 = cap.read()
    if not ok:
        raise RuntimeError(f"empty video {path}")
    c0 = centre_at(knots, 0)
    grey0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
    ref = highpass(sample_disc(grey0, c0[:2], c0[2]))
    scores = np.empty(n_frames, np.float64)
    scores[0] = 1.0
    # frame 0 already consumed
    for i in range(1, n_frames):
        ok, frame = cap.read()
        if not ok:
            scores = scores[:i]
            break
        c = centre_at(knots, i)
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scores[i] = masked_ncc(ref, highpass(sample_disc(grey, c[:2], c[2])), mask)
        if i % int(round(10 * fps)) == 0:
            print(f"  t={i / fps:.0f}s  NCC {scores[i]:.3f}", flush=True)
    cap.release()
    t = np.arange(len(scores)) / fps
    return t, scores


def find_period(t: np.ndarray, score: np.ndarray, fps: float):
    """First clear return to the frame-0 texture, after the surface has moved off."""
    k = int(round(0.4 * fps)) | 1
    smooth = np.convolve(score, np.ones(k) / k, mode="same")
    departed = np.flatnonzero(smooth < 0.3)
    peaks = []
    if len(departed) == 0:
        return None, smooth, peaks
    i0 = int(departed[0] + round(2 * fps))
    floor = float(np.median(smooth[i0:])) if i0 < len(smooth) else 0.0
    for i in range(max(i0, 1), len(smooth) - int(round(fps))):
        if smooth[i] >= smooth[i - 1] and smooth[i] > smooth[i + 1] and smooth[i] >= 0.2:
            y1, y2, y3 = smooth[i - 1], smooth[i], smooth[i + 1]
            denom = y1 - 2 * y2 + y3
            delta = 0.5 * (y1 - y3) / denom if abs(denom) > 1e-9 else 0.0
            peaks.append({"t_s": float(t[i] + delta / fps), "ncc": float(smooth[i]),
                          "prominence": float(smooth[i] - floor)})
    good = [p for p in peaks if p["ncc"] >= PEAK_NCC and p["prominence"] >= PEAK_PROM]
    # one full rotation is the earliest clear spike, not a later harmonic
    period = min(good, key=lambda p: p["t_s"]) if good else None
    return period, smooth, peaks


def shown_indices(f0: int, f1: int, step: int) -> list[int]:
    idxs = list(range(f0, f1 + 1, step))
    if not idxs:
        idxs = [f0]
    if idxs[-1] != f1 and f1 - idxs[-1] > step // 4:
        idxs.append(f1)
    return idxs


def run_klt_episodes(path: Path, fps: float, calib: Calib, period_s: float) -> list[dict]:
    """16 equal slices of [0, period]. KLT steps by 2 s inside each slice."""
    f_end = int(round(period_s * fps))
    edges = np.linspace(0, f_end, N_EPISODES + 1).round().astype(int)
    step = max(1, int(round(KLT_GAP_S * fps)))
    episodes = []
    wanted = {}
    for e, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        idxs = shown_indices(int(a), int(b), step)
        episodes.append({"index": e, "frame0": int(a), "frame1": int(b), "idxs": idxs, "frames": []})
        for j in idxs:
            wanted.setdefault(j, []).append(e)

    cap = cv2.VideoCapture(str(path))
    last = max(wanted)
    i = 0
    while i <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            try:
                g = fit_globe(frame, calib)
            except RuntimeError as err:
                print(f"  frame {i}: {err}", flush=True)
                g = None
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for e in wanted[i]:
                episodes[e]["frames"].append((i, grey, g))
        i += 1
    cap.release()

    rng = np.random.default_rng(0)
    rows = []
    for ep in episodes:
        got = [(fi, gy, g) for fi, gy, g in ep["frames"] if g is not None]
        t0 = ep["frame0"] / fps
        t1 = ep["frame1"] / fps
        row = {"index": ep["index"], "t0_s": t0, "t1_s": t1, "ok": False}
        if len(got) < 2:
            row["error"] = "fewer than 2 segmented frames"
            rows.append(row)
            print(f"  episode {ep['index'] + 1}: {row['error']}", flush=True)
            continue
        greys = [g for _, g, _ in got]
        globes = [g for _, _, g in got]
        times = [fi / fps for fi, _, _ in got]
        try:
            klt = KLT(greys[0], globes[0])
        except AttributeError:  # no corners on the first frame
            row["error"] = "no corners on the first frame"
            rows.append(row)
            print(f"  episode {ep['index'] + 1}: {row['error']}", flush=True)
            continue
        tracks = np.full((len(klt.p), len(greys), 2), np.nan)
        tracks[:, 0] = klt.p
        for k in range(1, len(greys)):
            klt.feed(greys[k])
            tracks[:, k] = klt.positions()
        _, _, ev = evaluate(tracks, greys, globes, calib, times, rng)
        last = ev[-1]
        dt = times[-1] - times[0]
        omega = last.get("omega_deg_s")
        angle = None if omega is None or dt <= 0 else float(omega * dt)
        row.update(ok=angle is not None, n_frames=len(greys), dt_s=dt,
                   alive=last.get("alive"), total=last.get("total"),
                   inlier_ratio=last.get("inlier_ratio"), ncc=last.get("ncc"),
                   omega_deg_s=omega, angle_deg=angle)
        rows.append(row)
        print(f"  episode {ep['index'] + 1}/{N_EPISODES}: "
              f"angle {angle if angle is not None else float('nan'):.2f} deg, "
              f"NCC {last.get('ncc') or float('nan'):.3f}, "
              f"alive {last.get('alive')}/{last.get('total')}", flush=True)
    return rows


def _angle_row(tracks, greys, globes, calib, times, rng, secs, calls) -> dict:
    _, _, ev = evaluate(tracks, greys, globes, calib, times, rng)
    last = ev[-1]
    dt = times[-1] - times[0]
    omega = last.get("omega_deg_s")
    angle = None if omega is None or dt <= 0 else float(omega * dt)
    return dict(ok=angle is not None, n_frames=len(greys), dt_s=dt,
                alive=last.get("alive"), total=last.get("total"),
                inlier_ratio=last.get("inlier_ratio"), ncc=last.get("ncc"),
                omega_deg_s=omega, angle_deg=angle,
                ms_per_frame=None if not calls else 1000.0 * secs / calls)


def sample_frames(f0: int, f1: int, gap_s: float, fps: float) -> list[int]:
    """Frame of the slice start, then the frame nearest each gap, then the end."""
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


def run_klt_compare(path: Path, fps: float, calib: Calib, period_s: float) -> list[dict]:
    """Same 16 slices of the measured turn.

    Every tracker starts from the same corners. One is fed every video frame.
    The others are fed at 0.25, 0.5, 1, 2 and 4 s. Each angle is the rotation
    from the first frame of the slice to the last.
    """
    import warnings
    warnings.filterwarnings("ignore", message="Best performing initialization did not converge")
    f_end = int(round(period_s * fps))
    edges = np.linspace(0, f_end, N_EPISODES + 1).round().astype(int)
    stepped = [(key, gap) for key, gap, _ in INTERVALS if gap is not None]
    sample = {key: [None] * N_EPISODES for key, _ in stepped}
    shown = set()
    for e, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        a, b = int(a), int(b)
        for key, gap in stepped:
            frames = sample_frames(a, b, gap, fps)
            sample[key][e] = set(frames)
            shown.update(frames)
    print(f"  segmenting {len(shown)} frames across {f_end + 1} "
          f"({period_s:.1f}s at {fps:.3f} fps)", flush=True)
    state = [None] * N_EPISODES
    rows = [None] * N_EPISODES
    cap = cv2.VideoCapture(str(path))
    n_fit = 0
    for i in range(f_end + 1):
        ok, frame = cap.read()
        if not ok:
            print(f"  video ended at frame {i}", flush=True)
            break
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        globe = None
        if i in shown:
            try:
                globe = fit_globe(frame, calib)
            except RuntimeError as err:
                print(f"  frame {i}: {err}", flush=True)
            n_fit += 1
            if n_fit % 50 == 0:
                print(f"  segmented {n_fit}/{len(shown)} (frame {i}/{f_end})", flush=True)
        ending = [e for e in range(N_EPISODES) if int(edges[e + 1]) == i]
        starting = [e for e in range(N_EPISODES) if int(edges[e]) == i]
        for e in ending:
            st = state[e]
            if st is not None and i != int(edges[e]) and globe is not None:
                st["every"].feed(grey)
                st["every_end"] = st["every"].positions()
                t = i / fps
                for key, _gap in stepped:
                    if i in sample[key][e]:
                        st[key].feed(grey)
                        st[key + "_end"] = (grey, globe, t, st[key].positions())
            rows[e] = _finish_episode(e, st, calib, edges, fps)
            state[e] = None
        for e in starting:
            if globe is None:
                rows[e] = {"index": e, "t0_s": i / fps, "t1_s": int(edges[e + 1]) / fps,
                           "ok": False, "error": "globe fit failed on the first frame"}
                print(f"  episode {e + 1}: {rows[e]['error']}", flush=True)
                continue
            t = i / fps
            st = {}
            for key, gap, _name in INTERVALS:
                tracker = KLT(grey, globe)
                st[key] = tracker
                st[key + "_p0"] = tracker.positions()
                if gap is not None:
                    st[key + "_g0"] = grey
                    st[key + "_globe0"] = globe
                    st[key + "_t0"] = t
                    st[key + "_end"] = None
            st["every_end"] = None
            state[e] = st
        for e in range(N_EPISODES):
            st = state[e]
            if st is None or i == int(edges[e]) or i == int(edges[e + 1]):
                continue
            st["every"].feed(grey)
            if globe is None:
                continue
            for key, _gap in stepped:
                if i in sample[key][e]:
                    st[key].feed(grey)
    cap.release()
    for e, st in enumerate(state):
        if rows[e] is None:
            rows[e] = _finish_episode(e, st, calib, edges, fps)
    return rows


def _endpoints(st, key):
    """Positions, greys, globes and times at the slice start and the slice end."""
    end = st.get(key + "_end")
    if end is None:
        return None
    grey1, globe1, t1, p1 = end
    tracks = np.stack([st[key + "_p0"], p1], axis=1)
    return tracks, [st[key + "_g0"], grey1], [st[key + "_globe0"], globe1], [st[key + "_t0"], t1]


def _finish_episode(e: int, st, calib, edges: np.ndarray, fps: float) -> dict:
    t0 = int(edges[e]) / fps
    t1 = int(edges[e + 1]) / fps
    row = {"index": e, "t0_s": t0, "t1_s": t1}
    if st is None or st.get("every_end") is None or st.get("steps_end") is None:
        row.update(ok=False, error="fewer than 2 segmented frames")
        print(f"  episode {e + 1}: {row['error']}", flush=True)
        return row
    grey1, globe1, t_end, _p1 = st["steps_end"]
    every_tracks = np.stack([st["every_p0"], st["every_end"]], axis=1)
    out = {
        "every": _angle_row(every_tracks, [st["steps_g0"], grey1], [st["steps_globe0"], globe1],
                            calib, [st["steps_t0"], t_end], np.random.default_rng(0),
                            st["every"].secs, st["every"].calls),
    }
    for key, gap, _name in INTERVALS:
        if gap is None:
            continue
        packed = _endpoints(st, key)
        if packed is None:
            row.update(ok=False, error=f"{key} missed the end frame")
            print(f"  episode {e + 1}: {row['error']}", flush=True)
            return row
        tracks, greys, globes, times = packed
        out[key] = _angle_row(tracks, greys, globes, calib, times, np.random.default_rng(0),
                              st[key].secs, st[key].calls)
    row.update(out)
    row["ok"] = all(out[k]["ok"] for k in out)
    bits = []
    for key, gap, _name in INTERVALS:
        ang = out[key]["angle_deg"]
        ncc_v = out[key]["ncc"]
        label = "every" if gap is None else f"{gap:g}s"
        bits.append(f"{label} {ang if ang is not None else float('nan'):.2f}°/"
                    f"{ncc_v if ncc_v is not None else float('nan'):.2f}")
    print(f"  episode {e + 1}/{N_EPISODES}: " + "  ".join(bits), flush=True)
    return row


def save_similarity_plot(results: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(results), 1, figsize=(11, 2.6 * len(results)), sharex=False,
                            constrained_layout=True)
    if len(results) == 1:
        axs = [axs]
    for ax, r in zip(axs, results):
        ax.plot(r["t"], r["score"], color="0.75", lw=0.6)
        ax.plot(r["t"], r["smooth"], color="C0", lw=1.2, label="smoothed NCC vs frame 0")
        if r["period"] is not None:
            ax.axvline(r["period"]["t_s"], color="C3", lw=1.2,
                       label=f"period {r['period']['t_s']:.2f} s")
        ax.set(ylabel="NCC", ylim=(-0.15, 1.05),
               title=f"{Path(r['video']).stem}   duration {r['duration_s']:.1f} s")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    axs[-1].set_xlabel("seconds from the first frame")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_klt_plot(results: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    have = [r for r in results if r.get("episodes")]
    if not have:
        return
    fig, axs = plt.subplots(len(have), 1, figsize=(11, 3.2 * len(have)), constrained_layout=True)
    if len(have) == 1:
        axs = [axs]
    for ax, r in zip(axs, have):
        eps = r["episodes"]
        x = np.arange(1, len(eps) + 1)
        ang = [e["angle_deg"] if e.get("angle_deg") is not None else np.nan for e in eps]
        share = 360.0 / N_EPISODES
        ax.bar(x, ang, color="C0", width=0.7, label="KLT angle in this episode")
        ax.axhline(share, color="C3", ls="--", label=f"equal share of 360° ({share:.1f}°)")
        total = r["klt_angle_deg"]
        ax.set_title(f"{Path(r['video']).stem}: similarity period {r['period']['t_s']:.2f} s, "
                     f"KLT sum {total:.1f}°" if total is not None else Path(r["video"]).stem)
        ax.set(xlabel="episode", ylabel="degrees", xticks=x)
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def pack(r: dict) -> dict:
    """JSON summary. The full curve stays in the npz."""
    period = r["period"]
    out = {
        "video": r["video"],
        "fps": r["fps"],
        "n_frames": r["n_frames"],
        "duration_s": r["duration_s"],
        "period_s": None if period is None else period["t_s"],
        "period_ncc": None if period is None else period["ncc"],
        "candidate_peaks": r["peaks"][:12],
        "score_at_1s": r.get("score_at_1s"),
        "score_at_end": r.get("score_at_end"),
        "score_max_after_3s": r.get("score_max_after_3s"),
        "period_lower_bound_s": None if period is not None else r["duration_s"],
    }
    if r.get("episodes"):
        total = r["klt_angle_deg"]
        out["klt_angle_deg"] = total
        out["klt_period_s"] = None if not total else 360.0 * period["t_s"] / total
        out["episodes"] = [{k: e[k] for k in e if k != "frames"} for e in r["episodes"]]
    return out


def rescore() -> int:
    """Recompute NCC from saved globe knots, after smoothing the centre track."""
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for name in NAMES:
        path = VIDEOS / name
        data = np.load(OUT / f"{path.stem}_similarity.npz")
        fps = float(1.0 / np.median(np.diff(data["t"])))
        knots = smooth_knots(data["knots"])
        n_frames = int(round(data["t"][-1] * fps)) + 1
        print(f"\n== {name}: rescore with smoothed centre ==", flush=True)
        t, score = similarity_curve(path, knots, fps, n_frames, None)
        period, smooth, peaks = find_period(t, score, fps)
        i1 = min(len(score) - 1, int(round(fps)))
        i3 = min(len(score) - 1, int(round(3 * fps)))
        rec = {
            "video": name, "fps": fps, "n_frames": int(len(score)),
            "duration_s": float(t[-1]),
            "knots": knots, "t": t, "score": score, "smooth": smooth,
            "period": period, "peaks": peaks,
            "score_at_1s": float(score[i1]), "score_at_end": float(score[-1]),
            "score_max_after_3s": float(score[i3:].max()),
            "episodes": [], "klt_angle_deg": None,
        }
        results.append(rec)
        print(f"  max NCC after 3s {rec['score_max_after_3s']:.3f}, "
              f"period {None if period is None else round(period['t_s'], 2)}", flush=True)
        np.savez(OUT / f"{path.stem}_similarity.npz", t=t, score=score, smooth=smooth, knots=knots)
    save_similarity_plot(results, OUT / "similarity.png")
    (OUT / "summary.json").write_text(json.dumps([pack(r) for r in results], indent=1), encoding="utf-8")
    print(f"wrote {OUT}", flush=True)
    return 0


def klt_from_curve(name: str) -> int:
    """Step 2 from a similarity curve already saved for this video."""
    path = VIDEOS / name
    data = np.load(OUT / f"{path.stem}_similarity.npz")
    t, score, smooth = data["t"], data["score"], data["smooth"]
    fps = float(1.0 / np.median(np.diff(t)))
    period, _, peaks = find_period(t, score, fps)
    if period is None:
        best = max(peaks, key=lambda p: p["ncc"]) if peaks else None
        print(f"no period in the saved curve"
              + (f" (best peak {best['ncc']:.3f} at {best['t_s']:.1f}s)" if best else ""),
              flush=True)
        return 1
    cap = cv2.VideoCapture(str(path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    calib = calib_for(w, h)
    print(f"period {period['t_s']:.3f}s (NCC {period['ncc']:.3f})", flush=True)
    print(f"KLT on {N_EPISODES} episodes of {period['t_s'] / N_EPISODES:.2f}s", flush=True)
    eps = run_klt_episodes(path, fps, calib, period["t_s"])
    angles = [e["angle_deg"] for e in eps if e.get("angle_deg") is not None]
    total = float(np.sum(angles)) if angles else None
    if total:
        print(f"KLT sum {total:.2f}° over {period['t_s']:.2f}s "
              f"-> period {360.0 * period['t_s'] / total:.2f}s "
              f"(similarity {period['t_s']:.2f}s)", flush=True)
    i1 = min(len(score) - 1, int(round(fps)))
    i3 = min(len(score) - 1, int(round(3 * fps)))
    rec = {
        "video": name, "fps": fps, "n_frames": int(len(score)),
        "duration_s": float(t[-1]), "t": t, "score": score, "smooth": smooth,
        "period": period, "peaks": peaks,
        "score_at_1s": float(score[i1]), "score_at_end": float(score[-1]),
        "score_max_after_3s": float(score[i3:].max()),
        "episodes": eps, "klt_angle_deg": total,
    }
    save_similarity_plot([rec], OUT / f"{path.stem}_similarity.png")
    save_klt_plot([rec], OUT / f"{path.stem}_klt.png")
    (OUT / f"{path.stem}_summary.json").write_text(json.dumps([pack(rec)], indent=1), encoding="utf-8")
    print(f"wrote {OUT}", flush=True)
    return 0


def compare_klt(name: str) -> int:
    """Every-frame KLT against 2 s KLT, on the turn measured by similarity."""
    path = VIDEOS / name
    data = np.load(OUT / f"{path.stem}_similarity.npz")
    t, score = data["t"], data["score"]
    fps = float(1.0 / np.median(np.diff(t)))
    period, _, _ = find_period(t, score, fps)
    if period is None:
        print("no similarity period for this video", flush=True)
        return 1
    cap = cv2.VideoCapture(str(path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    print(f"period {period['t_s']:.3f}s. comparing KLT step sizes", flush=True)
    rows = run_klt_compare(path, fps, calib_for(w, h), period["t_s"])
    summary = _compare_summary(period["t_s"], rows)
    for key, _gap, _name in INTERVALS:
        s = summary[key]
        print(f"{s['name']}: sum {s['angle_deg']:.2f}°  "
              f"error {s['angle_error_deg']:+.2f}° ({s['period_error_pct']:+.2f}% of the period)  "
              f"implied period {s['period_s']:.2f}s  mean NCC {s['ncc_mean']:.3f}", flush=True)
    out = {"video": name, "similarity_period_s": period["t_s"], "summary": summary, "episodes": rows}
    (OUT / f"{path.stem}_klt_compare.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    _save_compare_plot(path.stem, period["t_s"], rows, OUT / f"{path.stem}_klt_compare.png")
    _save_error_ncc_plot(summary, period["t_s"], fps, OUT / f"{path.stem}_klt_error_ncc.png")
    _save_interval_error_plot(summary, period["t_s"], fps, OUT / f"{path.stem}_klt_interval_error.png")
    print(f"wrote {OUT / (path.stem + '_klt_compare.json')}", flush=True)
    return 0


def _compare_summary(period_s: float, rows: list[dict]) -> dict:
    out = {}
    for key, _gap, name in INTERVALS:
        angles = [r[key]["angle_deg"] for r in rows if r.get(key) and r[key].get("angle_deg") is not None]
        nccs = [r[key]["ncc"] for r in rows if r.get(key) and r[key].get("ncc") is not None]
        total = float(np.sum(angles)) if angles else None
        implied = None if not total else 360.0 * period_s / total
        out[key] = {
            "name": name,
            "angle_deg": total,
            "angle_error_deg": None if total is None else total - 360.0,
            "period_s": implied,
            "period_error_s": None if implied is None else implied - period_s,
            "period_error_pct": None if implied is None else 100.0 * (implied - period_s) / period_s,
            "ncc_mean": float(np.mean(nccs)) if nccs else None,
            "n_episodes": len(angles),
        }
    return out


def _save_compare_plot(stem: str, period_s: float, rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(1, len(rows) + 1)
    width = 0.12
    share = 360.0 / N_EPISODES
    colours = ("C1", "C3", "C4", "C5", "C0", "C2")
    fig, ax = plt.subplots(figsize=(12, 4.6), constrained_layout=True)
    offsets = (np.arange(len(INTERVALS)) - (len(INTERVALS) - 1) / 2) * width
    for shift, (key, _gap, label), color in zip(offsets, INTERVALS, colours):
        ang = [r[key]["angle_deg"] if r.get(key) and r[key].get("angle_deg") is not None else np.nan
               for r in rows]
        ax.bar(x + shift, ang, width=width, label=label, color=color)
    ax.axhline(share, color="0.3", ls="--", label=f"equal share of 360° ({share:.1f}°)")
    ax.set_title(f"{stem}: angle over each slice of the {period_s:.1f} s turn")
    ax.set(xlabel="episode", ylabel="degrees", xticks=x)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, ncol=3)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _save_error_ncc_plot(summary: dict, period_s: float, fps: float, path: Path) -> None:
    """Mean NCC against period error, one point per tracker interval."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = ("C1", "C3", "C4", "C5", "C0", "C2")
    fig, ax = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
    for (key, gap, _name), color in zip(INTERVALS, colours):
        s = summary[key]
        label = "1/30 s" if gap is None else f"{gap:g} s"
        ax.scatter(s["ncc_mean"], s["period_error_pct"], s=110, color=color, label=label,
                   zorder=3, edgecolors="0.15", linewidths=0.6)
    ax.axhline(0, color="0.45", lw=0.8)
    ax.set(xlabel="mean NCC",
           ylabel=f"period error (%)\n(implied − {period_s:.1f} s) / {period_s:.1f} s")
    ax.set_title("Tracker interval on the measured turn")
    ax.grid(alpha=0.3)
    ax.legend(title="tracker interval", fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _save_interval_error_plot(summary: dict, period_s: float, fps: float, path: Path) -> None:
    """Tracker interval against period error."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = ("C1", "C3", "C4", "C5", "C0", "C2")
    fig, ax = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
    xs, labels = [], []
    for (key, gap, _name), color in zip(INTERVALS, colours):
        s = summary[key]
        dt = 1.0 / fps if gap is None else gap
        label = "1/30 s" if gap is None else f"{gap:g} s"
        xs.append(dt)
        labels.append(label)
        ax.scatter(dt, s["period_error_pct"], s=110, color=color, label=label,
                   zorder=3, edgecolors="0.15", linewidths=0.6)
    ax.axhline(0, color="0.45", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set(xlabel="tracker interval (s)",
           ylabel=f"period error (%)\n(implied − {period_s:.1f} s) / {period_s:.1f} s")
    ax.set_title("Tracker interval on the measured turn")
    ax.grid(alpha=0.3, which="major")
    ax.legend(title="tracker interval", fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    if "--rescore" in sys.argv:
        return rescore()
    if "--compare" in sys.argv:
        names = [a for a in sys.argv[1:] if not a.startswith("-")]
        if len(names) != 1:
            print("usage: python -m rotation.period_check --compare VIDEO.mp4", flush=True)
            return 1
        return compare_klt(names[0])
    if "--klt-only" in sys.argv:
        names = [a for a in sys.argv[1:] if not a.startswith("-")]
        if len(names) != 1:
            print("usage: python -m rotation.period_check --klt-only VIDEO.mp4", flush=True)
            return 1
        return klt_from_curve(names[0])
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or NAMES
    # A one-off video keeps its own plot and summary, so the three-video
    # result already in out/period/ is left as it is.
    alone = len(names) == 1 and names != NAMES
    stem = Path(names[0]).stem if alone else ""
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for name in names:
        path = VIDEOS / name
        print(f"\n== {name}: globe every {STEP_S:.0f}s ==", flush=True)
        knots, fps, n_frames, calib = globe_knots(path, STEP_S)
        knots = smooth_knots(knots)
        print(f"similarity, {n_frames} frames at {fps:.3f} fps", flush=True)
        t, score = similarity_curve(path, knots, fps, n_frames, calib)
        period, smooth, peaks = find_period(t, score, fps)
        i1 = min(len(score) - 1, int(round(fps)))
        i3 = min(len(score) - 1, int(round(3 * fps)))
        rec = {
            "video": name, "fps": fps, "n_frames": int(len(score)),
            "duration_s": float(t[-1]) if len(t) else 0.0,
            "knots": knots, "t": t, "score": score, "smooth": smooth,
            "period": period, "peaks": peaks, "calib": calib,
            "score_at_1s": float(score[i1]), "score_at_end": float(score[-1]),
            "score_max_after_3s": float(score[i3:].max()) if i3 < len(score) else None,
        }
        results.append(rec)
        if period is None:
            best = max(peaks, key=lambda p: p["ncc"]) if peaks else None
            print(f"NO full-rotation spike in {rec['duration_s']:.1f}s. "
                  f"NCC at 1s {score[i1]:.3f}, at end {score[-1]:.3f}"
                  + (f", best later peak {best['ncc']:.3f} at {best['t_s']:.1f}s" if best else ""),
                  flush=True)
        else:
            print(f"period {period['t_s']:.3f}s  (NCC {period['ncc']:.3f}, "
                  f"prominence {period['prominence']:.3f})", flush=True)
        np.savez(OUT / f"{path.stem}_similarity.npz", t=t, score=score, smooth=smooth,
                 knots=knots)

    save_similarity_plot(results, OUT / (f"{stem}_similarity.png" if alone else "similarity.png"))

    for rec in results:
        if rec["period"] is None:
            rec["episodes"] = []
            rec["klt_angle_deg"] = None
            continue
        print(f"\n== {rec['video']}: KLT on {N_EPISODES} episodes of "
              f"{rec['period']['t_s'] / N_EPISODES:.2f}s ==", flush=True)
        eps = run_klt_episodes(VIDEOS / rec["video"], rec["fps"], rec["calib"], rec["period"]["t_s"])
        rec["episodes"] = eps
        angles = [e["angle_deg"] for e in eps if e.get("angle_deg") is not None]
        rec["klt_angle_deg"] = float(np.sum(angles)) if angles else None
        if rec["klt_angle_deg"] is not None:
            implied = 360.0 * rec["period"]["t_s"] / rec["klt_angle_deg"]
            print(f"KLT sum {rec['klt_angle_deg']:.2f}° over {rec['period']['t_s']:.2f}s "
                  f"-> period {implied:.2f}s (similarity {rec['period']['t_s']:.2f}s)", flush=True)

    save_klt_plot(results, OUT / (f"{stem}_klt.png" if alone else "klt_vs_period.png"))
    summary = [pack(r) for r in results]
    summary_path = OUT / (f"{stem}_summary.json" if alone else "summary.json")
    summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
