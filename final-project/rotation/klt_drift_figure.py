"""KLT drift figure: chained 1-frame steps against a single 2 s step, and full-turn error against step length.

Run from final-project/:  python -m rotation.klt_drift_figure
Needs out/lookback/klt_drift_<video>.npz from klt_drift.py, and the videos for the frame images.
Writes out/lookback/klt_drift_points.png and klt_drift_points.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rotation.klt_drift import LOOK, RUNS, STEPS

RED, BLUE = "#d1495b", "#2b6cb0"
TURN_COLOURS = ("#222222", "#e08e0b")  # bottom panel: one line per video
K = 60


def along_across(C, D, g):
    """1-frame minus direct position, split along and across each point's 2 s motion."""
    c, e = C[:, g], D[:, g]
    m = e[K] - e[0]
    u = m / np.hypot(*m.T)[:, None]
    x = c - e
    return (x * u).sum(-1), x[..., 1] * u[:, 0] - x[..., 0] * u[:, 1], np.hypot(*m.T)


def main() -> None:
    plt.rcParams.update({"font.size": 11})
    fig = plt.figure(figsize=(15, 15.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.8])
    step_ax = fig.add_subplot(gs[2, :])
    J = {}
    for i, (v, (video, run, turn)) in enumerate(RUNS.items()):
        z = np.load(LOOK / f"klt_drift_{v}.npz")
        C, D, g = z["C"], z["D"], z["good"]
        g = g & np.isfinite(C).all((1, 3)) & np.isfinite(D).all((1, 3))
        n = len(C)
        q = np.load(run)
        R = [along_across(C[w], D[w], g[w]) for w in range(n)]
        al = np.concatenate([r[0] for r in R], 1)
        ac = np.concatenate([r[1] for r in R], 1)
        L = np.concatenate([r[2] for r in R])
        ratio = np.array([r[0][K].sum() / r[2].sum() for r in R])
        # a typical batch: gap ratio and motion both close to the median
        w = int(np.argmin(abs(ratio - np.median(ratio)) + 0.02 * abs(np.array([r[2].mean() for r in R]) - np.median(L))))
        s = int(z["s"][w])
        a1, c1, _ = R[w]

        # frame with the batch's motion and gap
        A = fig.add_subplot(gs[i, 0])
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, s + K)
        im = cap.read()[1][..., ::-1]
        cx, cy, r = q["cx"][s + K], q["cy"][s + K], q["radius"][s + K]
        A.imshow((im * 0.55).astype(np.uint8))
        e = D[w][K][g[w]]
        m = e - D[w][0][g[w]]
        x = C[w][K][g[w]] - e
        A.quiver(e[:, 0], e[:, 1], m[:, 0], m[:, 1], angles="xy", scale_units="xy", scale=1 / 3,
                 color="#8ecbff", width=0.0022, alpha=0.75)
        A.quiver(e[:, 0], e[:, 1], x[:, 0] * 20, x[:, 1] * 20, angles="xy", scale_units="xy", scale=1,
                 color="#ff5a5f", width=0.0034)
        A.set(xlim=(cx - 0.78 * r, cx + 0.78 * r), ylim=(cy + 0.78 * r, cy - 0.78 * r), xticks=[], yticks=[])
        A.set_title(f"{v}: one batch, {g[w].sum()} points ({s / 30:.0f}–{s / 30 + 2:.0f} s)\n"
                    f"blue: motion in 2 s (×3)   red: 1-frame minus 2 s (×20)", fontsize=10.5)

        # where every point ends up
        lim = 1.6 if i == 0 else 3.4
        A = fig.add_subplot(gs[i, 1])
        sub = np.random.default_rng(0).choice(al.shape[1], 6000, replace=False)
        A.scatter(al[K][sub], ac[K][sub], s=3, color="0.75", label=f"all {n} batches (6000 of {al.shape[1]:,} points)")
        A.scatter(a1[K], c1[K], s=13, color=RED, label="this batch")
        A.axvline(0, color="k", lw=0.8)
        A.axhline(0, color="k", lw=0.8)
        A.plot(a1[K].mean(), c1[K].mean(), "kX", ms=10, label="mean of this batch")
        A.set(xlim=(-lim, lim * 0.45), ylim=(-lim * 0.7, lim * 1.05),
              xlabel="along the motion (px)    ← behind | ahead →", ylabel="across the motion (px)",
              title=f"1-frame minus 2 s position after 2 s\n{100 * (al[K] < 0).mean():.0f}% of points end up behind")
        A.grid(alpha=0.3)
        A.legend(fontsize=9, loc="upper left")

        # how the gap builds up
        A = fig.add_subplot(gs[i, 2])
        t = np.arange(K + 1) / 30
        A.plot(t, a1, color=RED, lw=0.5, alpha=0.22)
        A.plot([], [], color=RED, lw=1, alpha=0.6, label="each point in the batch")
        A.plot(t, a1.mean(1), color="k", lw=2.4, label="mean of the batch")
        A.plot(t, al.mean(1), color=BLUE, lw=2, ls="--", label=f"mean of all {n} batches")
        A.axhline(0, color="k", lw=0.8)
        A.set(xlabel="seconds of 1-frame tracking", ylabel="gap along the motion (px)", ylim=(-lim, lim * 0.3),
              title="The gap grows as 1-frame steps add up")
        A.grid(alpha=0.3)
        A.legend(fontsize=9, loc="lower left")

        # full turn against step length
        T = turn / (n * K)  # scales the batches up to the whole turn
        an = np.array([(z["ends"][:, j] @ z["ax"]).sum() * T for j in range(len(STEPS))])
        err = an - 360
        A = step_ax
        A.plot(STEPS, err, "o-", color=TURN_COLOURS[i], lw=2.2, ms=7,
               label=f"{v}: {an[0]:.1f}° at 1 frame, {an[-1]:.1f}° at 2 s")
        J[v] = dict(batches=n, points=int(al.shape[1]), median_motion_px=float(np.median(L)),
                    mean_gap_along_px=float(al[K].mean()), gap_along_sd_px=float(al[K].std()),
                    mean_gap_across_px=float(ac[K].mean()), gap_across_sd_px=float(ac[K].std()),
                    behind_pct=float(100 * (al[K] < 0).mean()), gap_pct_of_motion=float(100 * al[K].sum() / L.sum()),
                    batches_behind_pct=float(100 * (ratio < 0).mean()),
                    points_outside_scatter_axes_pct=float(100 * ((al[K] < -lim) | (al[K] > lim * 0.45) |
                                                                 (ac[K] < -lim * 0.7) | (ac[K] > lim * 1.05)).mean()),
                    step_frames=list(STEPS), full_turn_deg=an.tolist(), full_turn_error_deg=err.tolist(),
                    per_frame_kabsch_sum_deg=float((z["step"] @ z["ax"]).sum() * T),
                    plotted_batch_start_frame=s, mean_gap_by_frame_px=al.mean(1).tolist())

    A = step_ax
    A.axhline(0, color="k", lw=0.8)
    A.set_xscale("log")
    A.set_xticks(STEPS)
    A.set_xticklabels([f"{h}\n({h / 30:.2g} s)" for h in STEPS])
    A.minorticks_off()
    A.set(xlabel="frames per KLT step (60 = the pipeline's 2 s lookback)",
          ylabel="full-turn error (°)\n(measured − 360°)",
          title="Shorter KLT steps lose more of the turn")
    A.grid(alpha=0.3)
    A.legend(loc="lower right")
    fig.savefig(LOOK / "klt_drift_points.png", dpi=110)
    plt.close(fig)
    (LOOK / "klt_drift_points.json").write_text(json.dumps(J, indent=1))
    for v, r in J.items():
        print(v, {k: (round(x, 2) if isinstance(x, float) else x) for k, x in r.items() if k != "mean_gap_by_frame_px"})


if __name__ == "__main__":
    main()
