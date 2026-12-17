"""Appendix C: how long should the spin-axis average be?

Run from final-project/:  python -m rotation.axis_window   (a few seconds)

Needs, in out/lookback/ (from lookback.py):
  full_rotation_600s_w2s_calibrated_cone.npz        Recording A, 600 s (lookback.py --period 600 --tag 600s)
  orange_floor6_full_600s_w2s_calibrated_cone.npz   Recording B, 600 s
  the four synced-pair runs listed in sway.PAIRS

Writes out/lookback/sway_axis_window.json and sway_axis_window_table.tex (tab:t3-window).

The pipeline's spin axis is the sum of every Kabsch rotation vector so far (step 8). Here it is replaced
by the sum over a trailing window whose length is a multiple of the AO's sway period T, and each
choice is scored on the saved rotation vectors, so no video pass is needed:
  axis error  RMS angle to the mean axis of the rest of the recording (A, B) or of the whole clip
              (floor 6, level 6, and the "all frames so far" row, which is scored from 100 s on);
  rate error  RMS difference from the rate on the fixed whole-recording axis, % of the mean rate;
  turn error  angle turned over the true period minus 360 degrees.
T is fitted to the AO's 3D centre for the long recordings and to the lower camera's 2D centre for the
synced pairs.
"""
from __future__ import annotations

import json

import numpy as np

import rotation.lookback as L
from rotation.compare_trackers import rays
from rotation import sway

LOOK = sway.LOOK
FPS = sway.FPS
G = sway.G
MULTIPLES = (.25, .5, .75, 1, 1.25, 1.5, 2, 3)
LONG = {
    # name: 600 s run, true period from the similarity method
    "full_rotation": (LOOK / "full_rotation_600s_w2s_calibrated_cone.npz", 464.766),
    "orange_floor6_full": (LOOK / "orange_floor6_full_600s_w2s_calibrated_cone.npz", 425.367),
}
u = sway.unit


def angd(x, y):
    return np.degrees(np.arccos(np.clip((u(x) * u(y)).sum(-1), -1, 1)))


def centre_3d(z, cal):
    """AO centre in globe radii, camera frame, from the fitted image centre and radius."""
    c = np.c_[z["cx"], z["cy"]].astype(float)
    al = np.arctan(z["radius"] / cal.K[0, 0])
    return rays(c, cal) / np.sin(al)[:, None]


def windowed(rv, W):
    """Sum of the rotation vectors over the last W frames, for every frame."""
    n = len(rv)
    cs = np.vstack([np.zeros(3), np.cumsum(rv, 0)])
    lo = np.maximum(np.arange(1, n + 1) - W, 0)
    return cs[1:] - cs[lo]


def long_recording(f, per, cal) -> dict:
    z = np.load(f)
    rv = z["rotvec"].copy()
    rv[:G] = 0
    n = len(rv)
    a = u(rv.sum(0))
    T = sway.sway_period(centre_3d(z, cal))
    ref = np.degrees(rv @ a) / 2
    N = int(round(per * FPS))
    tot = rv.sum(0)

    def turn(X):
        w = np.degrees((rv * X).sum(1)) / 2
        return float(np.degrees(rv[G] @ X[G]) + w[G + 1:N + 1].sum() / FPS - 360), w

    r = {}
    for m in ("frame",) + MULTIPLES + ("running",):
        if m == "frame":
            s, i0 = np.where(rv == 0, 1e-9, rv), G
        elif m == "running":
            s, i0 = np.cumsum(rv, 0), 3000
        else:
            W = int(round(m * T * FPS))
            s, i0 = windowed(rv, W), G + W - 1
        s = s.copy()
        s[:G] = a
        te, w = turn(u(s))
        e = np.arange(i0, n)
        err = angd(s[e], tot - s[e]) if m != "running" else angd(s[e], a[None])
        j = np.arange(3000, n)
        r[str(m)] = dict(window_s=None if isinstance(m, str) else m * T,
                         axis_rms_deg=float(np.sqrt((err ** 2).mean())),
                         rate_rms_deg_s=float(np.sqrt(((w - ref)[j] ** 2).mean())),
                         rate_rms_pct=float(100 * np.sqrt(((w - ref)[j] ** 2).mean()) / ref[j].mean()),
                         turn_error_deg=te)
    return dict(sway_period_s=T, windows=r)


def pair_upper(name) -> tuple[str, dict]:
    (la, _), (lb, fb) = sway.PAIRS[name]
    A, _, n = sway.pair_runs(name)
    T = sway.sway_period(A["c"])
    rv = np.load(fb)["rotvec"][:n].copy()
    rv[:G] = 0
    tot = rv.sum(0)
    r = {}
    for m in ("frame",) + tuple(q for q in MULTIPLES if q <= 1.5):
        if m == "frame":
            s, i0 = rv, G
        else:
            W = int(round(m * T * FPS))
            s, i0 = windowed(rv, W), G + W - 1
        r[str(m)] = dict(window_s=None if m == "frame" else m * T,
                         axis_rms_deg=float(np.sqrt((angd(s[i0:], tot[None]) ** 2).mean())))
    return lb, dict(sway_period_s=T, period_from=la, reference="whole-clip mean axis (includes the window)", windows=r)


def table(W) -> str:
    names = ([("frame", "Each frame alone")]
             + [(str(m), "1 sway period" if m == 1 else f"{m:g} sway periods") for m in MULTIPLES]
             + [("running", "All frames so far")])
    K = list(W)

    def row(m):
        g = lambda k, q, f: format(W[k]["windows"][m][q], f) if m in W[k]["windows"] else "--"
        return ([g(k, "axis_rms_deg", ".1f") for k in K] + [g(k, "rate_rms_pct", ".2f") for k in K[:2]]
                + [g(k, "turn_error_deg", "+.1f") for k in K[:2]])

    body = []
    for m, label in names:
        c = [f"${x}$" if x[0] in "+-" and x != "--" else x for x in row(m)]
        body.append("    " + " & ".join([label] + c) + r" \\")
    per = ", ".join(f"{W[k]['sway_period_s']:.1f}" for k in K)
    return "\n".join([
        r"% Needs \usepackage{booktabs}. Generated by rotation/axis_window.py",
        f"% Sway periods T = {per} s, in column order.",
        r"\begin{tabular}{lrrrrrrrr}",
        r"  \toprule",
        r"  & \multicolumn{4}{c}{Axis error ($^\circ$)} & \multicolumn{2}{c}{Rate error (\%)} & \multicolumn{2}{c}{Turn error ($^\circ$)} \\",
        r"  \cmidrule(lr){2-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}",
        r"  Window & A & B & Floor 6 & Level 6 & A & B & A & B \\",
        r"  \midrule",
        *body,
        r"  \bottomrule",
        r"\end{tabular}",
    ]) + "\n"


def main() -> None:
    cal = L._camera("calibrated", 1280, 800)
    W = {k: long_recording(f, per, cal) for k, (f, per) in LONG.items()}
    for name in sway.PAIRS:
        lb, r = pair_upper(name)
        W[lb] = r
    (LOOK / "sway_axis_window.json").write_text(json.dumps({"axis_window": W}, indent=1, default=float), encoding="utf-8")
    tex = table(W)
    (LOOK / "sway_axis_window_table.tex").write_text(tex, encoding="utf-8")
    print(tex)


if __name__ == "__main__":
    main()
