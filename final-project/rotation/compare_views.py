#!/usr/bin/env python3
"""Two synced views of the same globe: projected spin rate against time on one graph.

The rate is each frame's Kabsch rotation vector projected on the running spin
axis, rebuilt from the saved rotvec and spin_axis so older runs work too.

Runs on the lookback outputs:
    python -m rotation.lookback --video ..\\videos\\floor2_view_edit.mp4 --camera calibrated-left
    python -m rotation.lookback --video ..\\videos\\floor6_view_edit.mp4 --camera calibrated
    python -m rotation.compare_views

Any other pair: two "label=stem" views and a name for the output files.
    python -m rotation.compare_views "level 0=STEM_A" "level 6=STEM_B" --out NAME

Both clips are taken to start at the same instant. If one is longer, only the
shared part is compared.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out" / "lookback"
VIEWS = (("floor 2 (left camera)", "floor2_view_edit_w2s_calibrated-left_cone", "C0"),
         ("floor 6 (right camera)", "floor6_view_edit_w2s_calibrated_cone", "C3"))
SMOOTH_S = 10.0


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    ok = np.isfinite(x)
    k = np.ones(n)
    num = np.convolve(np.where(ok, x, 0.0), k, "same")
    den = np.convolve(ok.astype(float), k, "same")
    out = num / np.maximum(den, 1)
    out[den < n / 2] = np.nan
    return out


def _projection(z) -> np.ndarray:
    """Kabsch rotation vector projected on the running spin axis, as a rate (°/s)."""
    return np.degrees(np.einsum("ti,ti->t", z["rotvec"], z["spin_axis"])) / z["dt_s"]


TITLE = "Kabsch rotation vector projected on the running axis"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("views", nargs="*", metavar="label=stem")
    ap.add_argument("--out", default="floor2_vs_floor6")
    args = ap.parse_args()
    views = VIEWS
    if args.views:
        if len(args.views) != 2 or any("=" not in v for v in args.views):
            ap.error('give two views, each as "label=stem"')
        if args.out == ap.get_default("out"):
            ap.error("--out is needed, so the floor 2 / floor 6 result is not overwritten")
        views = tuple((*v.split("=", 1), c) for v, c in zip(args.views, ("C0", "C3")))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = []
    for label, stem, colour in views:
        z = np.load(OUT / f"{stem}.npz")
        meta = json.loads((OUT / f"{stem}.json").read_text(encoding="utf-8"))
        z = dict(z)
        z["rate"] = _projection(z)
        z["rate"][: meta["gap_frames"]] = np.nan
        data.append((label, z, meta, colour))
    shared = min(len(z["t_s"]) for _l, z, _m, _c in data)
    for _l, z, _m, _c in data:
        for key, value in z.items():
            z[key] = value[:shared]
    fps = data[0][2]["fps"]
    gap = data[0][2]["gap_frames"]
    n = int(round(SMOOTH_S * fps))
    t = data[0][1]["t_s"]
    a, b = data[0][1]["rate"], data[1][1]["rate"]
    ka, kb = data[0][1]["omega_kabsch_deg_s"], data[1][1]["omega_kabsch_deg_s"]
    m = np.isfinite(a) & np.isfinite(b) & (np.arange(len(a)) >= gap)
    sa, sb = _smooth(a, n), _smooth(b, n)
    ms = m & np.isfinite(sa) & np.isfinite(sb)

    report = {
        "fps": fps,
        "frames": int(len(a)),
        "compared_from_s": float(t[gap]),
        "smooth_s": SMOOTH_S,
        "series": TITLE,
        "views": {},
        "diff": {
            "mean_diff_deg_s": float(np.mean(a[m] - b[m])),
            "rms_diff_deg_s": float(np.sqrt(np.mean((a[m] - b[m]) ** 2))),
            "corr": float(np.corrcoef(a[m], b[m])[0, 1]),
            "smoothed_rms_diff_deg_s": float(np.sqrt(np.mean((sa[ms] - sb[ms]) ** 2))),
            "smoothed_corr": float(np.corrcoef(sa[ms], sb[ms])[0, 1]),
        },
        "kabsch": {
            "mean_diff_deg_s": float(np.nanmean(ka[m] - kb[m])),
            "rms_diff_deg_s": float(np.sqrt(np.nanmean((ka[m] - kb[m]) ** 2))),
            "corr": float(np.corrcoef(ka[m], kb[m])[0, 1]),
        },
    }
    for label, z, meta, _c in data:
        om = z["rate"][gap:]
        report["views"][label] = {
            "camera": meta["camera"],
            "turn_deg": float(z["rate"][gap] * z["dt_s"][gap] + np.nansum(om[1:]) / fps),
            "duration_s": float(z["t_s"][-1]),
            "mean_rate_deg_s": float(np.nanmean(om)),
            "std_rate_deg_s": float(np.nanstd(om)),
            "kabsch_mean_rate_deg_s": float(np.nanmean(z["omega_kabsch_deg_s"][gap:])),
            "radius_px_median": float(np.nanmedian(z["radius"])),
            "alive_median": float(np.median(z["alive"][gap:])),
            "spin_axis_camera": z["spin_axis"][-1].tolist(),
        }

    fig, ax = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, constrained_layout=True,
                           gridspec_kw={"height_ratios": [3, 1.4]})
    for label, z, meta, colour in data:
        om = z["rate"]
        v = report["views"][label]
        ax[0].plot(z["t_s"], om, color=colour, lw=0.6, alpha=0.45)
        ax[0].plot(z["t_s"], _smooth(om, n), color=colour, lw=2.2,
                   label=f"{label}: mean {v['mean_rate_deg_s']:.3f} °/s, "
                         f"{v['turn_deg']:.1f}° in {v['duration_s']:.1f} s")
    ax[0].set(ylabel="angular velocity (°/s)",
              title=f"{TITLE}, 2 s lookback, two synced views "
                    f"(thin: per frame, thick: {SMOOTH_S:.0f} s mean)")
    ax[0].legend(loc="upper right", fontsize=9)
    ax[0].grid(alpha=0.3)
    d = a - b
    d[~m] = np.nan
    ax[1].plot(t, d, color="0.5", lw=0.6, alpha=0.6, label="per frame")
    ax[1].plot(t, sa - sb, color="k", lw=1.8, label=f"{SMOOTH_S:.0f} s mean")
    ax[1].axhline(0, color="k", lw=0.6)
    r = report["diff"]
    ax[1].set(xlabel="seconds from the first frame", ylabel=f"{data[0][0].split(' (')[0]} − {data[1][0].split(' (')[0]} (°/s)",
              title=f"difference: mean {r['mean_diff_deg_s']:+.3f} °/s, RMS {r['rms_diff_deg_s']:.3f} °/s, "
                    f"correlation {r['corr']:.2f} per frame, {r['smoothed_corr']:.2f} smoothed")
    ax[1].legend(loc="upper right", fontsize=9)
    ax[1].grid(alpha=0.3)
    png = OUT / f"{args.out}.png"
    fig.savefig(png, dpi=120)
    plt.close(fig)
    png.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("diff", "kabsch")}),
          {k: round(v["turn_deg"], 2) for k, v in report["views"].items()})
    print(f"wrote {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
