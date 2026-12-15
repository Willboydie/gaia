#!/usr/bin/env python3
"""Rotation from the saved 2 s lookback pairs, without another video pass.

Each frame is tested against the previous rotation at the same rate, over
this frame's window. In the first 2 s the window grows from frame 0, so the
prediction turns further. After that every window is 2 s, so the prediction
is the previous rotation unchanged. Advancing it by ω Δt on every frame, as
before, added turn on each kept frame.
The pixel gate is 2 px. One agreement level both keeps that rotation and
stops the RANSAC search. Below the level, up to 50 two-point Kabsch samples
run. A frame that never reaches the level is logged.

From final-project/:

    C:\\Users\\Admin\\miniconda3\\python.exe -m rotation.pair_pipeline
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rotation.lookback import PERIOD_S, _advance  # noqa: E402
from rotation.compare_trackers import ang, kabsch, rot_angle  # noqa: E402

PAIRS = Path(__file__).resolve().parent / "out" / "lookback" / "arducam_20261203_132427_818_w2s_pairs.npz"
OUT = PAIRS.with_name(PAIRS.stem + "_pipeline_agree.json")
PIXEL_PX = 2.0
AGREE = (0.75, 0.85, 0.95)
MAX_ITERS = 50


def _fraction(P: np.ndarray, Q: np.ndarray, R: np.ndarray, thr: float) -> float:
    return float(np.mean(ang(Q, P @ R.T) < thr))


def _ransac(P: np.ndarray, Q: np.ndarray, thr: float, agree: float, rng: np.random.Generator):
    """Sample Kabsch fits until agreement reaches `agree`, or 50 trials are used."""
    n = len(P)
    best_R = None
    best_frac = -1.0
    trials = 0
    for _ in range(MAX_ITERS):
        trials += 1
        i, j = rng.choice(n, 2, replace=False)
        if abs(float(P[i] @ P[j])) > 0.9995:
            continue
        R = kabsch(P[[i, j]], Q[[i, j]])
        frac = _fraction(P, Q, R, thr)
        if frac > best_frac:
            best_R = R
            best_frac = frac
            if frac >= agree:
                inl = ang(Q, P @ R.T) < thr
                if int(inl.sum()) >= 3:
                    R = kabsch(P[inl], Q[inl])
                    frac = _fraction(P, Q, R, thr)
                    return R, frac, trials, True
                return R, frac, trials, True
    reached = best_frac >= agree
    return best_R, float(best_frac), trials, reached


def _cumulative(angle_deg: np.ndarray, omega_deg_s: np.ndarray, gap: int, fps: float) -> float:
    cum = 0.0
    if gap < len(angle_deg) and np.isfinite(angle_deg[gap]):
        cum = float(angle_deg[gap])
    if gap + 1 < len(omega_deg_s):
        cum += float(np.nansum(omega_deg_s[gap + 1:]) / fps)
    return cum


def run_level(pair0, pair1, radius, dt_s, t_s, agree: float, gap: int, fps: float) -> dict:
    n = len(pair0)
    angle = np.full(n, np.nan)
    omega = np.full(n, np.nan)
    R = None
    dt_prev = 0.0
    rng = np.random.default_rng(0)
    n_keep = 0
    n_ransac = 0
    failures = []
    for t in range(n):
        ok = np.isfinite(pair0[t]).all(axis=1) & np.isfinite(pair1[t]).all(axis=1)
        if int(ok.sum()) < 3 or not np.isfinite(radius[t]) or not (dt_s[t] > 0):
            continue
        P = pair0[t, ok].astype(np.float64)
        Q = pair1[t, ok].astype(np.float64)
        thr = PIXEL_PX / float(radius[t])
        if R is None:
            R = kabsch(P, Q)
        else:
            # Same rate over this frame's window: unchanged once it is 2 s.
            predicted = _advance(R, rot_angle(R) / dt_prev, float(dt_s[t]) - dt_prev)
            frac = _fraction(P, Q, predicted, thr)
            if frac >= agree:
                R = predicted
                n_keep += 1
            else:
                fitted, best, trials, reached = _ransac(P, Q, thr, agree, rng)
                n_ransac += 1
                if fitted is None or not reached:
                    failures.append({
                        "frame": int(t),
                        "t_s": float(t_s[t]),
                        "predicted_agree_pct": round(100.0 * frac, 2),
                        "best_agree_pct": None if best < 0 else round(100.0 * best, 2),
                        "iterations": trials,
                    })
                if fitted is not None:
                    R = fitted
        dt_prev = float(dt_s[t])
        angle[t] = np.degrees(rot_angle(R))
        omega[t] = angle[t] / float(dt_s[t])
    total = _cumulative(angle, omega, gap, fps)
    implied = None if total <= 0 else 360.0 * PERIOD_S / total
    return {
        "threshold_px": PIXEL_PX,
        "agree": agree,
        "angle_deg": total,
        "angle_error_deg": total - 360.0,
        "implied_period_s": implied,
        "period_error_pct": None if implied is None else 100.0 * (implied - PERIOD_S) / PERIOD_S,
        "frames_kept": n_keep,
        "frames_ransac": n_ransac,
        "events_below": failures,
        "omega_deg_s": omega,
    }


def _save_velocity_error_plot(omega: np.ndarray, gap: int, path: Path) -> None:
    """Rate error of one agreement level against the constant ground-truth speed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    truth = 360.0 / PERIOD_S
    frames = np.arange(gap, len(omega))
    err = omega[frames] - truth
    ok = np.isfinite(err)
    fig, ax = plt.subplots(figsize=(11, 4.2), constrained_layout=True)
    ax.plot(frames[ok], err[ok], color="C0", lw=0.6)
    ax.axhline(0.0, color="0.25", ls="--", lw=1.0,
               label=f"mean ground truth, {truth:.3f} °/s")
    ax.set(xlabel="frame number", ylabel="angular velocity error (°/s)")
    ax.set_title("95% agreement at 2 px, minus 360° / 464.77 s")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    z = np.load(PAIRS)
    meta_path = PAIRS.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fps = float(meta["fps"])
    gap = int(meta["gap_frames"])
    rows = []
    for agree in AGREE:
        row = run_level(z["pair0"], z["pair1"], z["radius"], z["dt_s"], z["t_s"], agree, gap, fps)
        if agree == 0.95:
            plot = OUT.with_name(PAIRS.stem + "_pipeline_agree95_omega_error.png")
            _save_velocity_error_plot(row["omega_deg_s"], gap, plot)
            print(f"wrote {plot}", flush=True)
        row.pop("omega_deg_s")
        rows.append(row)
        print(f"{100 * agree:.0f}%: angle {row['angle_deg']:.2f}°  "
              f"error {row['angle_error_deg']:+.2f}°  "
              f"implied {row['implied_period_s']:.2f} s  "
              f"({row['period_error_pct']:+.2f}%)  "
              f"kept {row['frames_kept']}  ransac {row['frames_ransac']}  "
              f"never reached {len(row['events_below'])}", flush=True)
        for event in row["events_below"][:12]:
            print(f"    frame {event['frame']}  predicted {event['predicted_agree_pct']:.1f}%  "
                  f"best {event['best_agree_pct']}% after {event['iterations']}", flush=True)
        if len(row["events_below"]) > 12:
            print(f"    … {len(row['events_below']) - 12} more", flush=True)
    OUT.write_text(json.dumps({
        "video": meta["video"],
        "similarity_period_s": PERIOD_S,
        "threshold_px": PIXEL_PX,
        "max_iterations": MAX_ITERS,
        "ground_truth_deg": 360.0,
        "levels": rows,
    }, indent=1), encoding="utf-8")
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
