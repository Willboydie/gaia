"""Report figures: lower-camera sway against upper-camera axis wobble, and the period similarity trace.

Run from final-project/:  python -m rotation.report_figures

The sway figure uses the floor 2 / floor 6 synced pair only. Floor 2 (the lower camera) gives the
globe-centre movement over the 2 s lookback; floor 6 gives the Kabsch rotation vectors. Each third
of the clip is predicted by a linear fit to the other two thirds, leaving out 2 s either side of the
held-out third. The chance level is the 95th percentile of the same held-out R^2 after circularly
shifting the sway by at least 5 s.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
LOOK = HERE / "out" / "lookback"
PERIOD = HERE / "out" / "period"
FPS = 30.0
G = 60  # 2 s lookback, in frames

LOWER = ("floor 2", LOOK / "floor2_view_edit_w2s_calibrated-left_cone.npz")
UPPER = ("floor 6", LOOK / "floor6_view_edit_w2s_calibrated_cone.npz")


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def load(path: Path, n: int) -> dict:
    """Tilt of each rotation vector away from the clip's mean axis, and the 2 s centre movement."""
    z = np.load(path)
    rv = z["rotvec"][:n]
    a = unit(rv[G:].sum(0))
    eh = unit(np.array([1.0, 0, 0]) - a[0] * a)          # image right, orthogonal to the axis
    ev = np.cross(a, eh)                                  # towards the camera for a vertical axis
    if abs(ev[1]) > 0.2:
        ev *= -np.sign(ev[1])
    along = rv @ a
    tilt = np.degrees(np.arctan2(np.c_[rv @ eh, rv @ ev], along[:, None]))
    dev = np.degrees(np.arccos(np.clip(unit(rv) @ a, -1, 1)))
    c = np.c_[z["cx"], z["cy"]][:n].astype(float)
    d = np.full((n, 2), np.nan)
    d[G:] = c[G:] - c[:-G]
    return dict(tilt=tilt, dev=dev, c=c - c.mean(0), d=d)


def sway_period(x, lo=15.0, hi=40.0) -> float:
    """One sine period shared by both centre coordinates, on top of a straight-line trend."""
    n = len(x)
    t = np.arange(n) / FPS
    X = np.c_[np.ones(n), t - t.mean()]
    x = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
    periods = np.arange(lo, hi, 0.1)
    err = []
    for p in periods:
        B = np.c_[np.cos(2 * np.pi * t / p), np.sin(2 * np.pi * t / p), X]
        err.append(((x - B @ np.linalg.lstsq(B, x, rcond=None)[0]) ** 2).sum())
    return float(periods[int(np.argmin(err))])


def fit(X, y):
    return np.linalg.lstsq(np.c_[X, np.ones(len(X))], y, rcond=None)[0]


def apply(X, w):
    return np.c_[X, np.ones(len(X))] @ w


def r2(y, p) -> float:
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def heldout(d, o, k=3, gap=G):
    """Predict each of k contiguous blocks from a fit to the rest, leaving out `gap` frames either side."""
    n = len(d)
    p = np.full_like(o, np.nan)
    b = np.linspace(0, n, k + 1).astype(int)
    for i in range(k):
        train = np.ones(n, bool)
        train[max(0, b[i] - gap):b[i + 1] + gap] = False
        p[b[i]:b[i + 1]] = apply(d[b[i]:b[i + 1]], fit(d[train], o[train]))
    return p


def angle(tilt):
    """Total deviation angle from its two tilt components."""
    return np.degrees(np.arctan(np.hypot(*np.tan(np.radians(tilt)).T)))


def chance95(d, o, score, min_shift=150, step=15) -> float:
    return float(np.percentile([score(np.roll(d, s, 0), o) for s in range(min_shift, len(d) - min_shift, step)], 95))


def sway_figure() -> dict:
    (la, fa), (lb, fb) = LOWER, UPPER
    n = min(len(np.load(f)["cx"]) for f in (fa, fb))
    A, B = load(fa, n), load(fb, n)
    t = np.arange(G, n) / FPS
    d, o, dev = A["d"][G:], B["tilt"][G:], B["dev"][G:]
    q = heldout(d, o)
    mq = angle(q)
    T = sway_period(A["c"])
    comp = [r2(o[:, k:k + 1], q[:, k:k + 1]) for k in (0, 1)]
    corr = float(np.corrcoef(mq, dev)[0, 1])
    res = dict(
        lower_sway_period_s=T,
        r2_tilt_heldout=r2(o, q),
        r2_chance95=chance95(d, o, lambda d, o: r2(o, heldout(d, o))),
        r2_components=comp,
        corr_deviation_angle=corr,
        corr_chance95=chance95(d, o, lambda d, o: float(np.corrcoef(angle(heldout(d, o)), angle(o))[0, 1])),
        median_deviation_deg=float(np.median(dev)),
    )

    meas, pred = "#222222", "#d1495b"
    fig, ax = plt.subplots(4, 1, figsize=(8, 9.2), sharex=True, constrained_layout=True)
    fig.suptitle(f"{la.capitalize()} sway predicts the axis wobble seen from {lb}", fontsize=12)

    a = ax[0]
    a.plot(t, d[:, 0], color="#2b6cb0", lw=1.3, label="horizontal")
    a.plot(t, d[:, 1], color="#e08e0b", lw=1.3, label="vertical (+ = down)")
    a.axhline(0, color="k", lw=0.6)
    m = np.abs(d).max()
    a.set_ylim(-1.15 * m, 1.5 * m)
    a.set_title(f"{la} globe-fit centre movement over 2 s (sway period about {T:.0f} s)", fontsize=10)
    a.set_ylabel(f"{la} centre\nmovement (px)")
    a.legend(fontsize=8, loc="upper right", ncol=2)

    for k, lab in enumerate((f"{lb} tilt to image\nright (°)", f"{lb} tilt towards\nthe camera (°)")):
        a = ax[1 + k]
        a.plot(t, o[:, k], color=meas, lw=1.0, label="measured (Kabsch)")
        a.plot(t, q[:, k], color=pred, lw=1.6, label=f"predicted from {la} sway")
        a.axhline(0, color="k", lw=0.6)
        lo, hi = min(o[:, k].min(), q[:, k].min()), max(o[:, k].max(), q[:, k].max())
        a.set_ylim(lo - 0.06 * (hi - lo), hi + 0.42 * (hi - lo))
        a.set_ylabel(lab)
        a.legend(fontsize=8, loc="upper right", ncol=2, title=f"held-out R² = {comp[k]:.2f}", title_fontsize=8)

    a = ax[3]
    a.plot(t, dev, color=meas, lw=1.0, label="measured (Kabsch)")
    a.plot(t, mq, color=pred, lw=1.6, label=f"predicted from {la} sway")
    a.set(ylabel=f"{lb} deviation from\nmean spin axis (°)", xlabel="seconds from the first frame",
          ylim=(0, 1.42 * max(dev.max(), mq.max())))
    a.legend(fontsize=8, loc="upper right", ncol=2, title=f"correlation = {corr:.2f}", title_fontsize=8)

    for a in ax:
        a.grid(alpha=0.3)
    fig.savefig(LOOK / "lower_sway_predicts_deviation.png", dpi=150)
    plt.close(fig)
    (LOOK / "lower_sway_predicts_deviation.json").write_text(json.dumps({f"{la} -> {lb}": res}, indent=1))
    return res


def similarity_figure() -> None:
    z = np.load(PERIOD / "arducam_20261203_132427_818_similarity.npz")
    s = json.loads((PERIOD / "arducam_20261203_132427_818_summary.json").read_text())[0]
    T = s["period_s"]
    fig, ax = plt.subplots(figsize=(11, 2.6), constrained_layout=True)
    ax.plot(z["t"], z["smooth"], color="C0", lw=1.2, label="NCC with frame 0 (0.4 s moving average)")
    ax.axvline(T, color="C3", lw=1.2, label=f"period {T:.2f} s")
    ax.set(xlabel="seconds from the first frame", ylabel="NCC", ylim=(-0.15, 1.05),
           title="full_rotation: similarity to the first frame")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(PERIOD / "period_similarity.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(sway_figure(), indent=1))
    similarity_figure()
