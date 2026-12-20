"""Shared helpers for the sway analyses (Task 3 evaluation, Appendices B and C).

Not run on its own. Used by task3_report_figures.py, spin_rate_sway.py and axis_window.py.

The AO swings slowly (period about 24 s) while it spins. These helpers turn a pipeline run
(out/lookback/<stem>.npz, written by lookback.py) into:
  - the tilt of each Kabsch rotation vector away from the run's mean spin axis, and
  - the movement of the fitted globe centre over the same 2 s lookback,
and fit one to the other with held-out blocks and a time-shift chance level.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LOOK = HERE / "out" / "lookback"
FPS = 30.0
G = 60  # the 2 s lookback, in frames

# The synced pairs: (label of the lower camera, its run), (label of the upper camera, its run).
PAIRS = {
    "floor 2 / floor 6": (("floor 2", LOOK / "floor2_view_edit_w2s_calibrated-left_cone.npz"),
                          ("floor 6", LOOK / "floor6_view_edit_w2s_calibrated_cone.npz")),
    "level 0 / level 6": (("level 0", LOOK / "3f v2 level 0 black_w2s_calibrated-left_cone.npz"),
                          ("level 6", LOOK / "3f v2 level 6 orange_w2s_calibrated_cone.npz")),
}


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
    """One sine period shared by all columns of x, on top of a straight-line trend."""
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
    """95th percentile of `score` after circularly shifting the predictor by at least 5 s."""
    return float(np.percentile([score(np.roll(d, s, 0), o) for s in range(min_shift, len(d) - min_shift, step)], 95))


def pair_runs(name: str) -> tuple[dict, dict, int]:
    """Load both runs of a synced pair, cut to their shared length."""
    (_, fa), (_, fb) = PAIRS[name]
    n = min(len(np.load(f)["cx"]) for f in (fa, fb))
    return load(fa, n), load(fb, n), n
