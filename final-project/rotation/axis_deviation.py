#!/usr/bin/env python3
"""Where each plain Kabsch rotation axis points, relative to the mean spin axis.

Each frame's Kabsch rotation vector v (saved by rotation.lookback) is split
into two tilt angles away from the spin axis a, in a basis fixed to the camera:

    horizontal  e_h = camera +x (image right) made perpendicular to a
    vertical    e_v = a x e_h, signed so that it points towards image up (-y)

    horizontal angle = atan2(v . e_h, v . a)
    vertical angle   = atan2(v . e_v, v . a)

so (0, 0) is v along a, and the distance from the origin is about the angle
between v and a. The axis a is the mean of all the Kabsch rotation vectors of
the turn (default), or with --running the running mean the pipeline used at
that frame (rotation.lookback's spin_axis). Time is the colour.

From final-project/:

    C:\\Users\\Admin\\miniconda3\\python.exe -m rotation.axis_deviation
    C:\\Users\\Admin\\miniconda3\\python.exe -m rotation.axis_deviation --running
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out" / "lookback"
RUN = OUT / "full_rotation_w2s_calibrated_cone.npz"


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def tilt_angles(rotvec: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Horizontal and vertical tilt (deg) of each rotvec from axis, plus the full angle (deg).

    rotvec is (T, 3); axis is (3,) or (T, 3) unit vectors in camera coordinates.
    """
    a = np.broadcast_to(axis, rotvec.shape)
    x = np.array([1.0, 0.0, 0.0])
    e_h = _unit(x - np.einsum("ti,i->t", a, x)[:, None] * a)
    e_v = np.cross(a, e_h)
    e_v *= np.where(e_v[:, 1] > 0, -1.0, 1.0)[:, None]   # point towards image up (-y)
    along = np.einsum("ti,ti->t", rotvec, a)
    horiz = np.degrees(np.arctan2(np.einsum("ti,ti->t", rotvec, e_h), along))
    vert = np.degrees(np.arctan2(np.einsum("ti,ti->t", rotvec, e_v), along))
    full = np.degrees(np.arccos(np.clip(np.einsum("ti,ti->t", _unit(rotvec), a), -1, 1)))
    return horiz, vert, full


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps, colors

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", type=Path, default=RUN, help="lookback .npz with rotvec and spin_axis")
    p.add_argument("--running", action="store_true",
                   help="measure from the running mean axis at each frame, not the whole-turn mean")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    z = np.load(args.run)
    t, rv = z["t_s"], z["rotvec"]
    ok = np.all(np.isfinite(rv), axis=1) & (np.linalg.norm(np.nan_to_num(rv), axis=1) > 0)
    if args.running:
        ok &= np.all(np.isfinite(z["spin_axis"]), axis=1)
        axis = z["spin_axis"][ok]
        ref = "running mean spin axis"
    else:
        axis = _unit(rv[ok].sum(axis=0))
        ref = "mean spin axis of the turn"
    t, rv = t[ok], rv[ok]
    h, v, full = tilt_angles(rv, axis)

    rms_h, rms_v = np.sqrt(np.mean(h ** 2)), np.sqrt(np.mean(v ** 2))
    print(f"{args.run.name}: {len(t)} frames, reference = {ref}")
    if not args.running:
        print(f"  mean axis (camera) = {np.round(axis, 4).tolist()}")
    print(f"  horizontal  mean {h.mean():+.2f}°  RMS {rms_h:.2f}°")
    print(f"  vertical    mean {v.mean():+.2f}°  RMS {rms_v:.2f}°")
    print(f"  angle to axis  median {np.median(full):.2f}°  95th pct {np.percentile(full, 95):.2f}°")

    # one-hue sequential ramp for time; the palest end is cut so early frames stay visible on white
    cmap = colors.LinearSegmentedColormap.from_list(
        "time", colormaps["Blues"](np.linspace(0.3, 1.0, 256)))

    fig, ax = plt.subplots(figsize=(7.2, 6.4), constrained_layout=True)
    ax.axhline(0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.axvline(0, color="#b0b0b0", lw=0.8, zorder=0)
    sc = ax.scatter(h, v, c=t, cmap=cmap, s=4, lw=0, alpha=0.6, rasterized=True)
    ax.plot(0, 0, marker="+", ms=14, mew=2, color="#222222", zorder=3)
    ax.annotate(ref, (0, 0), xytext=(8, 8), textcoords="offset points", fontsize=9, color="#222222")

    lim = np.abs(np.r_[h, v]).max() * 1.05
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("horizontal tilt from axis (°)   + = towards image right")
    ax.set_ylabel("vertical tilt from axis (°)   + = towards image up")
    ax.set_title(f"Plain Kabsch rotation axis vs {ref}\n"
                 f"{args.run.stem}: RMS horizontal {rms_h:.1f}°, vertical {rms_v:.1f}°, "
                 f"median angle {np.median(full):.1f}°", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    n_out = int(np.sum((np.abs(h) > lim) | (np.abs(v) > lim)))
    if n_out:
        ax.text(0.99, 0.01, f"{n_out} frame{'s' if n_out > 1 else ''} outside the view", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color="#666666")
    fig.colorbar(sc, ax=ax, shrink=0.85, label="time (s)").solids.set_alpha(1)

    out = args.out or OUT / f"{args.run.stem}_axis_deviation{'_running' if args.running else ''}.png"
    fig.savefig(out, dpi=160)
    print(f"  saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
