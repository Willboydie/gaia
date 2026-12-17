"""Task 3 report: headline angular-velocity figure, synced-pair table and the numbers quoted in the text.

Run from final-project/:  python -m rotation.task3_report_figures

Writes to out/lookback/:
  headline_omega.png        similarity to frame 0 (both full turns) above the real-time rate over the same turns
  synced_pairs_table.tex    two-view agreement and sway -> tilt prediction for both synced pairs
  task3_numbers.json        every other number the Task 3 text quotes (rate range, lag cost, start-up)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rotation import report_figures as rf

HERE = Path(__file__).resolve().parent
LOOK = HERE / "out" / "lookback"
PERIOD = HERE / "out" / "period"
FPS = 30.0
G = 60  # 2 s lookback, in frames

FULL = [
    ("Recording A", LOOK / "full_rotation_w2s_calibrated_cone.npz", PERIOD / "arducam_20261203_132427_818_similarity.npz", "#2b6cb0"),
    ("Recording B", LOOK / "orange_floor6_full_w2s_calibrated_cone.npz", PERIOD / "orange_floor6_full_similarity.npz", "#d1495b"),
]
PERIODS = {"Recording A": 464.77, "Recording B": 425.37}

PAIRS = [
    ("floor 2 / floor 6", LOOK / "floor2_view_edit_w2s_calibrated-left_cone.npz",
     LOOK / "floor6_view_edit_w2s_calibrated_cone.npz", LOOK / "floor2_vs_floor6.json"),
    ("level 0 / level 6", LOOK / "3f v2 level 0 black_w2s_calibrated-left_cone.npz",
     LOOK / "3f v2 level 6 orange_w2s_calibrated_cone.npz", LOOK / "3f_v2_level0_vs_level6.json"),
]


def boxcar(x, n):
    """Centred moving average over n samples, NaN where the window is incomplete."""
    out = np.full(len(x), np.nan)
    c = np.cumsum(np.r_[0, x])
    h = n // 2
    out[h:len(x) - (n - 1 - h)] = (c[n:] - c[:-n]) / n
    return out


def rate_stats(z, T) -> dict:
    t, w = z["t_s"], np.nan_to_num(z["omega_deg_s"])
    ok = t >= G / FPS                     # first full 2 s lookback
    w10 = boxcar(w, int(10 * FPS))
    turn = t <= T
    # Lag cost: the estimate at t is the mean over [t - 2 s, t], centred 1 s in the past. Compare it with the
    # same series 1 s later (centred on t). Both are smoothed over 2 s first so tracking noise mostly cancels
    # and what is left is the systematic error from reporting a 1 s old rate.
    s = boxcar(w, G)
    lag = s[:-30] - s[30:]
    m = np.isfinite(lag) & ok[:-30]
    mean_rate = 360.0 / T
    slope = np.gradient(w10, 1 / FPS)
    return dict(
        mean_rate_true=mean_rate,
        rate_min_10s=float(np.nanmin(w10[ok & turn])),
        rate_max_10s=float(np.nanmax(w10[ok & turn])),
        rate_p5_frame=float(np.percentile(w[ok & turn], 5)),
        rate_p95_frame=float(np.percentile(w[ok & turn], 95)),
        max_abs_slope_10s=float(np.nanmax(np.abs(slope[ok & turn]))),
        lag_rms=float(np.sqrt(np.mean(lag[m] ** 2))),
        lag_rms_pct=float(100 * np.sqrt(np.mean(lag[m] ** 2)) / mean_rate),
        lag_p95_pct=float(100 * np.percentile(np.abs(lag[m]), 95) / mean_rate),
        lag_max_pct=float(100 * np.max(np.abs(lag[m])) / mean_rate),
        startup_peak_first_2s=float(np.max(w[t < G / FPS])),
    )


def headline() -> dict:
    fig, ax = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True, constrained_layout=True,
                           gridspec_kw=dict(height_ratios=[1, 2]))
    out = {}
    for name, f, sim, col in FULL:
        T = PERIODS[name]
        s = np.load(sim)
        ax[0].plot(s["t"], s["smooth"], color=col, lw=1.0, label=f"{name}: period {T:.2f} s")
        ax[0].axvline(T, color=col, lw=1.0, ls="--")
        z = np.load(f)
        t, w = z["t_s"], np.nan_to_num(z["omega_deg_s"])
        a_T = json.loads(f.with_suffix(".json").read_text())["accuracy"]["angle_deg"]   # as in the accuracy table
        ax[1].plot(t[1:], w[1:], color=col, lw=0.4, alpha=0.35)
        ax[1].plot(t, boxcar(w, int(10 * FPS)), color=col, lw=1.6,
                   label=f"{name}: integrated over its period = {a_T:.1f}°")
        ax[1].axhline(360 / T, color=col, lw=1.0, ls=":")
        out[name] = rate_stats(z, T) | dict(integrated_deg=a_T)
    ax[0].set(ylabel="NCC with\nframe 0", ylim=(-0.1, 1.05))
    ax[0].set_title("Similarity to the first frame (period ground truth)", fontsize=10)
    ax[0].legend(fontsize=8, loc="upper center", ncol=2)
    ax[1].set(ylabel="angular velocity (°/s)", xlabel="seconds from the first frame", ylim=(0.35, 1.3))
    ax[1].set_title("Real-time angular velocity, 2 s lookback (thin: per frame, thick: 10 s mean, "
                    "dotted: 360° / period)", fontsize=10)
    ax[1].legend(fontsize=8, loc="lower right")
    for a in ax:
        a.grid(alpha=0.3)
    ax[1].set_xlim(0, 610)
    fig.savefig(LOOK / "headline_omega.png", dpi=200)
    plt.close(fig)
    return out


def sway_r2(fa, fb) -> dict:
    n = min(len(np.load(f)["cx"]) for f in (fa, fb))
    A, B = rf.load(fa, n), rf.load(fb, n)
    d, o = A["d"][G:], B["tilt"][G:]
    q = rf.heldout(d, o)
    return dict(
        r2=rf.r2(o, q),
        chance95=rf.chance95(d, o, lambda d, o: rf.r2(o, rf.heldout(d, o))),
        sway_period_s=rf.sway_period(A["c"]),
        median_dev_deg=float(np.median(B["dev"][G:])),
    )


def pairs() -> dict:
    out = {}
    for name, fa, fb, js in PAIRS:
        j = json.loads(js.read_text())
        v = list(j["views"].values())
        ra, rb = v[0]["mean_rate_deg_s"], v[1]["mean_rate_deg_s"]
        out[name] = dict(
            duration_s=v[0]["duration_s"], rate_lower=ra, rate_upper=rb,
            diff_pct=100 * abs(ra - rb) / ((ra + rb) / 2),
            rate_sd=[v[0]["std_rate_deg_s"], v[1]["std_rate_deg_s"]],
            rms_diff=j["diff"]["rms_diff_deg_s"], rms_diff_pct=100 * j["diff"]["rms_diff_deg_s"] / ((ra + rb) / 2),
            corr=j["diff"]["corr"], corr10=j["diff"]["smoothed_corr"],
        ) | sway_r2(fa, fb)

    rows = []
    for name, r in out.items():
        rows.append(
            f"    {name} & {r['duration_s']:.0f} & {r['rate_lower']:.3f} / {r['rate_upper']:.3f} & {r['diff_pct']:.1f} & "
            f"{r['rms_diff']:.3f} ({r['rms_diff_pct']:.1f}\\%) & {r['corr']:.2f} / {r['corr10']:.2f} & "
            f"{r['r2']:.2f} ({r['chance95']:.2f}) \\\\")
    tex = "\n".join([
        "% Needs \\usepackage{booktabs}. Generated by rotation/task3_report_figures.py",
        "\\begin{tabular}{lrcrrcc}",
        "  \\toprule",
        "  Synced pair & Length & Mean rate (\\textdegree/s) & Diff. & RMS diff. (\\textdegree/s) & $r$ frame / 10\\,s "
        "& Sway$\\to$tilt $R^2$ (chance) \\\\",
        "  & (s) & lower / upper & (\\%) & & & \\\\",
        "  \\midrule",
        *rows,
        "  \\bottomrule",
        "\\end{tabular}",
    ])
    (LOOK / "synced_pairs_table.tex").write_text(tex + "\n")
    return out


def pair_rates_figure() -> None:
    """Both synced pairs side by side: per-frame rate (thin) and 10 s mean (thick) from each camera."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.7), constrained_layout=True)
    cols = ("#2b6cb0", "#d1495b")
    for a, (name, fa, fb, js) in zip(ax, PAIRS):
        j = json.loads(js.read_text())
        n = min(len(np.load(f)["t_s"]) for f in (fa, fb))
        means = [v["mean_rate_deg_s"] for v in j["views"].values()]
        for f, lab, col, mu in zip((fa, fb), name.split(" / "), cols, means):
            z = np.load(f)
            t, w = z["t_s"][:n], np.nan_to_num(z["omega_deg_s"][:n])
            ok = t >= G / FPS
            a.plot(t[ok], w[ok], color=col, lw=0.4, alpha=0.35)
            a.plot(t, boxcar(w, int(10 * FPS)), color=col, lw=1.6, label=f"{lab}: mean {mu:.3f} °/s")
        a.set_title(f"{name}: RMS difference {j['diff']['rms_diff_deg_s']:.3f} °/s, "
                    f"r = {j['diff']['corr']:.2f} per frame", fontsize=9)
        a.set(xlabel="seconds from the first frame")
        a.legend(fontsize=8, loc="upper right")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("angular velocity (°/s)")
    ax[1].set_ylim(0.75, 1.1)
    fig.savefig(LOOK / "synced_pairs_rates.png", dpi=200)
    plt.close(fig)


def sway_figure_compact() -> None:
    """Fig. 10 without its bottom panel: floor 2 centre movement, then floor 6 tilt measured and predicted."""
    (la, fa), (lb, fb) = rf.LOWER, rf.UPPER
    n = min(len(np.load(f)["cx"]) for f in (fa, fb))
    A, B = rf.load(fa, n), rf.load(fb, n)
    t = np.arange(G, n) / FPS
    d, o = A["d"][G:], B["tilt"][G:]
    q = rf.heldout(d, o)
    comp = [rf.r2(o[:, k:k + 1], q[:, k:k + 1]) for k in (0, 1)]
    fig, ax = plt.subplots(3, 1, figsize=(10, 4.6), sharex=True, constrained_layout=True)
    a = ax[0]
    a.plot(t, d[:, 0], color="#2b6cb0", lw=1.2, label="horizontal")
    a.plot(t, d[:, 1], color="#e08e0b", lw=1.2, label="vertical (+ = down)")
    a.axhline(0, color="k", lw=0.6)
    a.set_ylabel(f"{la} centre\nmovement (px)")
    a.legend(fontsize=8, loc="upper right", ncol=2)
    a.set_ylim(-5, 7)
    for k, lab in enumerate((f"{lb} tilt to\nimage right (°)", f"{lb} tilt towards\nthe camera (°)")):
        a = ax[1 + k]
        a.plot(t, o[:, k], color="#222222", lw=0.9, label="measured (Kabsch)")
        a.plot(t, q[:, k], color="#d1495b", lw=1.5, label=f"predicted from {la} sway (held-out R² = {comp[k]:.2f})")
        a.axhline(0, color="k", lw=0.6)
        lo, hi = min(o[:, k].min(), q[:, k].min()), max(o[:, k].max(), q[:, k].max())
        a.set_ylim(lo - 0.06 * (hi - lo), hi + 0.45 * (hi - lo))
        a.set_ylabel(lab)
        a.legend(fontsize=8, loc="upper right", ncol=2)
    ax[2].set_xlabel("seconds from the first frame")
    for a in ax:
        a.grid(alpha=0.3)
    fig.savefig(LOOK / "lower_sway_predicts_tilt.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    pair_rates_figure()
    sway_figure_compact()
    res = dict(full_turns=headline(), synced_pairs=pairs())
    (LOOK / "task3_numbers.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
