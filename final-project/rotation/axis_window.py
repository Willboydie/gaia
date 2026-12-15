#!/usr/bin/env python3
"""How long should the spin-axis average be?

The spin axis is the mean of the Kabsch rotation vectors in a trailing window,
and the rate is each frame's rotation vector projected on it. The axis only
enters after Kabsch, so every window is scored on one run's saved rotation
vectors; `python -m rotation.lookback --axis-window W` gives the same numbers
for one window (checked for 30 s).

Windows run from the 2 s lookback to the whole turn. A window as long as the
turn never drops a frame, so it is the default running mean. "Current frame"
uses each rotation's own axis, which makes the projection the plain Kabsch
angle.

From final-project/:

    C:\\Users\\Admin\\miniconda3\\python.exe -m rotation.axis_window
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out" / "lookback"
RUN = OUT / "full_rotation_w2s_calibrated.npz"
PERIOD_S = 464.7664949324523
WINDOWS_S = (2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 240.0, PERIOD_S)


def window_axis(rotvec: np.ndarray, win: int) -> np.ndarray:
    """Unit mean of the rotation vectors in frames t-win+1 .. t (NaN frames skipped)."""
    filled = np.nan_to_num(rotvec)
    csum = np.cumsum(filled, axis=0)
    total = csum.copy()
    total[win:] -= csum[:-win]
    norm = np.linalg.norm(total, axis=1, keepdims=True)
    axis = np.where(norm > 0, total / np.where(norm > 0, norm, 1), np.nan)
    axis[~np.all(np.isfinite(rotvec), axis=1)] = np.nan
    return axis


def integrate(angle_deg: np.ndarray, dt: np.ndarray, gap: int, fps: float) -> float:
    rate = angle_deg / dt
    return float(angle_deg[gap] + np.nansum(rate[gap + 1:]) / fps)


def label(w: float) -> str:
    return "whole turn" if w >= PERIOD_S - 1e-6 else f"{w:g} s"


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors

    z = np.load(RUN)
    meta = json.loads(RUN.with_suffix(".json").read_text(encoding="utf-8"))
    fps, gap = meta["fps"], meta["gap_frames"]
    t, dt, rv = z["t_s"], z["dt_s"], z["rotvec"]
    truth = 360.0 / PERIOD_S
    whole = np.nansum(rv[gap:], axis=0)
    whole /= np.linalg.norm(whole)

    def tilt_angles(axis):
        """Lean of the axis in the image (from image up, + to the right) and its tilt toward the camera."""
        up = -axis[:, 1] * np.sign(-whole[1])        # image y points down
        lean = np.degrees(np.arctan2(axis[:, 0] * np.sign(-whole[1]), up))
        toward = np.degrees(np.arcsin(np.clip(-axis[:, 2] * np.sign(-whole[1]), -1, 1)))
        return lean, toward

    rows, axes = [], {}
    k_angle = np.radians(z["angle_kabsch_deg"])
    for w in ("frame",) + WINDOWS_S:
        if w == "frame":
            angle = np.degrees(k_angle)
            axis = rv / np.linalg.norm(rv, axis=1, keepdims=True)
            name = "current frame"
        else:
            axis = window_axis(rv, max(1, int(round(w * fps))))
            angle = np.degrees(np.einsum("ti,ti->t", rv, axis))
            name = label(w)
        rate = angle / dt
        off = np.degrees(np.arccos(np.clip(axis @ whole, -1, 1)))
        tot = integrate(angle, dt, gap, fps)
        after = t >= 30.0
        rows.append({
            "window": name,
            "window_s": None if w == "frame" else float(w),
            "turn_deg": tot,
            "turn_error_deg": tot - 360.0,
            "rate_rms_error_deg_s": float(np.sqrt(np.nanmean((rate[gap:] - truth) ** 2))),
            "rate_rms_error_after_30s_deg_s": float(np.sqrt(np.nanmean((rate[after] - truth) ** 2))),
            "axis_off_whole_median_deg": float(np.nanmedian(off[gap:])),
            "axis_off_whole_p95_deg": float(np.nanpercentile(off[gap:], 95)),
            "axis_off_whole_after_30s_median_deg": float(np.nanmedian(off[after])),
        })
        axes[name] = (axis, off)

    report = {"run": RUN.name, "frames": int(len(t)), "truth_deg_s": truth,
              "whole_turn_axis": whole.tolist(), "windows": rows}
    (OUT / "full_rotation_axis_window.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    # axis over time, one colour per window
    norm = colors.LogNorm(vmin=WINDOWS_S[0], vmax=WINDOWS_S[-1])
    cmap = cm.viridis
    fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True, constrained_layout=True)
    for w in WINDOWS_S:
        axis, off = axes[label(w)]
        lean, toward = tilt_angles(axis)
        c = cmap(norm(w))
        lw = 1.8 if w >= PERIOD_S - 1e-6 else 0.9
        ax[0].plot(t, off, color=c, lw=lw)
        ax[1].plot(t, lean, color=c, lw=lw)
        ax[2].plot(t, toward, color=c, lw=lw)
    lean_w, toward_w = tilt_angles(whole[None, :])
    ax[1].axhline(lean_w[0], color="k", lw=0.8, ls="--")
    ax[2].axhline(toward_w[0], color="k", lw=0.8, ls="--")
    ax[0].set_yscale("log")
    ax[0].set(ylabel="angle from the whole-turn axis (°)", ylim=(0.05, 60),
              title="Spin axis estimate over the turn: mean Kabsch rotation vector over a trailing window")
    ax[1].set(ylabel="lean in the image (°, + right)")
    ax[2].set(ylabel="tilt toward the camera (°)", xlabel="seconds from the first frame")
    for a in ax:
        a.grid(alpha=0.3)
        a.axvline(gap / fps, color="0.6", lw=0.6)
    for a, lo, hi in ((ax[1], -10, 30), (ax[2], 0, 60)):
        a.set_ylim(lo, hi)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    bar = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.01)
    bar.set_ticks(list(WINDOWS_S))
    bar.set_ticklabels([label(w) for w in WINDOWS_S])
    bar.set_label("axis window")
    fig.savefig(OUT / "full_rotation_axis_window.png", dpi=110)
    plt.close(fig)

    # accuracy against window length
    ws = np.array([r["window_s"] for r in rows[1:]])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    ax[0].plot(ws, [r["turn_error_deg"] for r in rows[1:]], "o-", color="C1", label="projection")
    ax[0].axhline(rows[0]["turn_error_deg"], color="C0", ls="--", label="current frame (plain Kabsch)")
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set(xscale="log", xlabel="axis window (s)", ylabel="turn error (°)", title="Error on the full turn")
    ax[1].plot(ws, [r["rate_rms_error_deg_s"] for r in rows[1:]], "o-", color="C1", label="all frames")
    ax[1].plot(ws, [r["rate_rms_error_after_30s_deg_s"] for r in rows[1:]], "s--", color="C2", label="after 30 s")
    ax[1].axhline(rows[0]["rate_rms_error_deg_s"], color="C0", ls="--", label="current frame (plain Kabsch)")
    ax[1].set(xscale="log", xlabel="axis window (s)", ylabel="rate RMS error (°/s)", title="Per-frame rate error")
    for a in ax:
        a.set_xticks(ws)
        a.set_xticklabels([label(w) for w in ws], rotation=30)
        a.grid(alpha=0.3)
        a.legend(fontsize=9)
    fig.savefig(OUT / "full_rotation_axis_window_accuracy.png", dpi=110)
    plt.close(fig)

    print(f"{'window':<14}{'turn':>9}{'error':>9}{'rate RMS':>10}{'after 30s':>11}{'axis off (median, p95)':>26}")
    for r in rows:
        print(f"{r['window']:<14}{r['turn_deg']:9.2f}{r['turn_error_deg']:+9.2f}"
              f"{r['rate_rms_error_deg_s']:10.4f}{r['rate_rms_error_after_30s_deg_s']:11.4f}"
              f"{r['axis_off_whole_median_deg']:13.2f}°{r['axis_off_whole_p95_deg']:9.2f}°")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
