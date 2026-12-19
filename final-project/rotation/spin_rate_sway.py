"""Appendix B: the ripple in the spin rate at the sway period follows the AO's sway.

Run from final-project/:  python -m rotation.spin_rate_sway   (about a minute)

Needs, in out/lookback/ (from lookback.py):
  full_rotation_w2s_calibrated_cone.npz            Recording A, one full turn
  orange_floor6_full_600s_w2s_calibrated_cone.npz  Recording B, all 600 s (lookback.py --period 600 --tag 600s)
  the four synced-pair runs listed in sway.PAIRS

Writes out/lookback/spin_rate_vs_sway.png (fig:t3-spin-sway) and spin_rate_vs_sway.json.

Long recordings: the rate on a fixed whole-run axis and the sway velocity (sideways and in depth) are
band-passed to 15-35 s. The multiple coherence of the rate with the sway at 1/25 Hz is measured over
75 s Hann blocks; its chance level comes from randomising the phase of each block of the rate.
Synced pairs: both cameras' rates are low-passed at 5 s with a quartic trend removed. The cameras'
correlation, and the R^2 of their mean rate against the lower camera's sway velocity, are compared with
the same quantities after shifting one series in time by at least 5 s.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import signal
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rotation import sway

LOOK = sway.LOOK
FPS = sway.FPS
G = sway.G
F_RIGHT = 882.6  # focal length of the right (floor 6) camera at 1280 x 800, in pixels

RUNS = {
    "full_rotation": LOOK / "full_rotation_w2s_calibrated_cone.npz",
    "orange600": LOOK / "orange_floor6_full_600s_w2s_calibrated_cone.npz",
    "floor2": LOOK / "floor2_view_edit_w2s_calibrated-left_cone.npz",
    "floor6": LOOK / "floor6_view_edit_w2s_calibrated_cone.npz",
    "level0": LOOK / "3f v2 level 0 black_w2s_calibrated-left_cone.npz",
    "level6": LOOK / "3f v2 level 6 orange_w2s_calibrated_cone.npz",
}


def load(key: str) -> dict:
    """Rate on the fixed whole-run axis, and the 2 s change in centre and size, from frame 60 on.

    Centre and radius are in degrees of the globe's own radius, so the cameras are comparable.
    """
    z = dict(np.load(RUNS[key]))
    rv = z["rotvec"]
    ok = np.all(np.isfinite(rv), 1)
    ok[:G] = False
    a = sway.unit(rv[ok].sum(0))
    R = np.nanmean(z["radius"])
    fix = np.degrees(rv @ a) / 2
    c = np.degrees(np.c_[z["cx"], z["cy"], z["radius"]] / R)
    for j in range(3):
        bad = ~np.isfinite(c[:, j])
        c[bad, j] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), c[~bad, j])
    d = np.full_like(c, np.nan)
    d[G:] = (c[G:] - c[:-G]) / 2
    return dict(fix=fix[G:], d=d[G:], n=len(rv) - G, radius=R)


def bandpass(x, lo=10, hi=40):
    sos = signal.butter(2, [1 / hi, 1 / lo], "band", fs=FPS, output="sos")
    return signal.sosfiltfilt(sos, np.nan_to_num(x - np.nanmean(x, 0)), axis=0)


def fit(X, y):
    X = np.c_[X, np.ones(len(X))]
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    return 1 - np.var(y - X @ w) / np.var(y), w


def null(X, y, m=150, q=95):
    return np.percentile([fit(np.roll(X, k, 0), y)[0] for k in range(m, len(y) - m, 30)], q)


def coherence(X, y, f0=1 / 25, L=2250):
    """Multiple coherence of y with the columns of X at one frequency (Hann blocks, 50% overlap).

    The chance level is from 4000 copies of y with each block's phase randomised.
    """
    w = np.hanning(L)
    e = np.exp(-2j * np.pi * f0 * np.arange(L) / FPS) * w
    starts = range(0, len(y) - L + 1, L // 2)
    FX = np.array([e @ signal.detrend(X[i:i + L], axis=0) for i in starts])
    fy = np.array([e @ signal.detrend(y[i:i + L], axis=0) for i in starts])

    def coh(fy):
        b, *_ = np.linalg.lstsq(FX, fy, rcond=None)
        return 1 - np.sum(abs(fy - FX @ b) ** 2) / np.sum(abs(fy) ** 2), b

    r, b = coh(fy)
    rng = np.random.default_rng(0)
    nl = [coh(fy * np.exp(2j * np.pi * rng.random(len(fy))))[0] for _ in range(4000)]
    return r, np.percentile(nl, 95), np.mean(np.array(nl) >= r), b


def lowpass_detrend(x, q=4):
    t = np.linspace(-1, 1, len(x))
    x = signal.sosfiltfilt(signal.butter(2, 1 / 5, "low", fs=FPS, output="sos"), x, axis=0)
    return x - np.polynomial.polynomial.polyval(t, np.polynomial.polynomial.polyfit(t, x, q)).T


def main() -> None:
    J = {}
    fig, ax = plt.subplots(4, 1, figsize=(13, 13), constrained_layout=True)
    for a, k, nm in ((ax[0], "full_rotation", "full_rotation"), (ax[1], "orange600", "orange_floor6_full (600 s)")):
        v = load(k)
        D = np.c_[v["d"][:, 0], v["d"][:, 2] * F_RIGHT / v["radius"]]   # sideways, and depth from the size change
        c, n95, p, _ = coherence(D, v["fix"])
        y = bandpass(v["fix"], 15, 35)
        X = bandpass(D, 15, 35)
        r, w = fit(X, y)
        t = np.arange(len(y)) / FPS + 2
        a.plot(t, y, color="C3", lw=1.6, label="spin rate, 15–35 s band")
        a.plot(t, np.c_[X, np.ones(len(X))] @ w, color="k", lw=1.2, label="predicted from sway velocity (sideways + depth)")
        a.set_title(f"{nm}: coherence at the sway period {c:.2f} (95% chance level {n95:.2f})", fontsize=10)
        J[nm] = dict(coherence=c, chance95=n95, p=p, band_R2=r, sway_peak_deg_s=float(y.std() * 2 ** .5),
                     mean_rate=float(v["fix"].mean()), share_of_rate_variance=float(y.var() / v["fix"].var()))
    for a, (A, B), (na, nb) in ((ax[2], ("floor2", "floor6"), ("floor 2", "floor 6")),
                                (ax[3], ("level0", "level6"), ("level 0", "level 6"))):
        u, v = load(A), load(B)
        n = min(u["n"], v["n"])
        ra, rb = lowpass_detrend(u["fix"][:n]), lowpass_detrend(v["fix"][:n])
        D = lowpass_detrend(u["d"][:n, :2])
        m = (ra + rb) / 2
        r, w = fit(D, m)
        nl = null(D, m)
        c = np.corrcoef(ra, rb)[0, 1]
        cn = np.percentile([np.corrcoef(ra, np.roll(rb, k))[0, 1] for k in range(150, n - 150, 30)], 95)
        rd, ndl = fit(D, ra - rb)[0], null(D, ra - rb)
        t = np.arange(n) / FPS + 2
        a.plot(t, ra, color="C0", lw=1.6, label=f"spin rate, {na}")
        a.plot(t, rb, color="C3", lw=1.6, label=f"spin rate, {nb}")
        a.plot(t, np.c_[D, np.ones(n)] @ w, color="k", lw=1.2, label=f"predicted from {na} sway velocity")
        a.set_title(f"{na} / {nb}: the cameras agree r = {c:.2f} (95% chance {cn:.2f}); "
                    f"sway explains R² = {r:.2f} of their mean (95% chance {nl:.2f})", fontsize=10)
        J[f"{na} / {nb}"] = dict(camera_corr=c, camera_corr_chance95=cn, r2_mean_vs_sway=r, r2_chance95=nl,
                                 r2_difference_vs_sway=rd, r2_difference_chance95=ndl,
                                 sway_peak_deg_s=float(m.std() * 2 ** .5),
                                 mean_rate=float((u["fix"][:n].mean() + v["fix"][:n].mean()) / 2))
    for a in ax:
        a.grid(alpha=.3)
        a.axhline(0, color=".5", lw=.6)
        a.set_ylabel("rate − slow trend (°/s)")
        a.legend(fontsize=8, loc="upper right", ncol=3)
    ax[-1].set_xlabel("seconds from the first frame")
    fig.suptitle("Spin rate at the sway period, against sway velocity", fontsize=12)
    fig.savefig(LOOK / "spin_rate_vs_sway.png", dpi=105)
    plt.close(fig)
    (LOOK / "spin_rate_vs_sway.json").write_text(json.dumps(J, indent=1, default=float), encoding="utf-8")
    for k, v in J.items():
        print(k, {a: round(float(b), 4) for a, b in v.items()})


if __name__ == "__main__":
    main()
