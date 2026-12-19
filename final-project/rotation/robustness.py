"""Appendix E (fig:t3-robust) and the image-quality numbers in the Task 3 evaluation.

Run from final-project/, one step at a time or all in order:

    python -m rotation.robustness stress   # 22 degradations x 2 recordings, 45 s each (~30 min on 6 cores)
    python -m rotation.robustness score    # rate error of each degraded run against the undegraded one
    python -m rotation.robustness props    # brightness, noise, texture and new images/s, every 5 s (~5 min)
    python -m rotation.robustness illum    # lighting on the globe averaged over one turn (~5 min)
    python -m rotation.robustness plot     # lighting_robustness.png / .json
    python -m rotation.robustness all

Needs the 600 s runs out/lookback/<video>_600s_w2s_calibrated_cone.npz (lookback.py --period 600 --tag 600s)
and the videos full_rotation.mp4 and orange_floor6_full.mp4.

Intermediates go to out/robustness/; the figure and its numbers to out/lookback/lighting_robustness.{png,json}.

stress: the same 45 s (frames 6000-7349) of each recording is degraded synthetically and run through the
unchanged pipeline (lookback.run with its decoder replaced). A frame that only repeats the previous image
(Recording B is padded to 30 fps) is degraded once, so repeated frames stay identical.
score: the rate on the undegraded run's mean axis, compared after a 1 s mean, from 3 s on.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import rotation.lookback as L

HERE = Path(__file__).resolve().parent
LOOK = HERE / "out" / "lookback"
ROB = HERE / "out" / "robustness"
VIDEOS = HERE.parent.parent / "videos"
G = 60
N_FRAMES = 1350          # 45 s
START = 6000             # 200 s into each recording
RECORDINGS = {
    # video, 600 s run, frames in one turn
    "full_rotation": (VIDEOS / "full_rotation.mp4", LOOK / "full_rotation_600s_w2s_calibrated_cone.npz", 13943),
    "orange_floor6_full": (VIDEOS / "orange_floor6_full.mp4", LOOK / "orange_floor6_full_600s_w2s_calibrated_cone.npz", 12761),
}
# Approximate globe centre x and radius at frame START, for the one-sided shading ramp.
CENTRE_X = {"full_rotation": (700, 273), "orange_floor6_full": (750, 229)}

# g: brightness gain, n: noise sigma, b: blur sigma, s: shading depth across the globe, f: flicker depth
# (10 s cycle), st: brightness step to this gain over 1 s half way, h: keep every h-th image, j: JPEG quality.
DEGRADATIONS = {
    "base": {}, "dark 0.5": dict(g=.5), "dark 0.25": dict(g=.25), "dark 0.1": dict(g=.1),
    "bright 1.5": dict(g=1.5), "bright 2.5": dict(g=2.5),
    "noise 5": dict(n=5), "noise 15": dict(n=15), "noise 30": dict(n=30),
    "blur 1.5": dict(b=1.5), "blur 3": dict(b=3), "blur 6": dict(b=6),
    "shade 50": dict(s=.5), "shade 80": dict(s=.8), "flicker 30": dict(f=.3), "flicker 60": dict(f=.6),
    "step 0.5": dict(st=.5), "fps 10": dict(h=3), "fps 5": dict(h=6), "fps 2": dict(h=15),
    "jpeg 10": dict(j=10), "low light combo": dict(g=.44, n=5, h=3),
}
LABELS = {
    "dark 0.5": "brightness × 0.5", "dark 0.25": "brightness × 0.25", "dark 0.1": "brightness × 0.1",
    "bright 1.5": "brightness × 1.5", "bright 2.5": "brightness × 2.5",
    "noise 5": "added noise σ 5", "noise 15": "added noise σ 15", "noise 30": "added noise σ 30",
    "blur 1.5": "blur σ 1.5 px", "blur 3": "blur σ 3 px", "blur 6": "blur σ 6 px",
    "shade 50": "one side 50% darker", "shade 80": "one side 80% darker",
    "flicker 30": "brightness cycles by 30% (10 s)", "flicker 60": "brightness cycles by 60% (10 s)",
    "step 0.5": "lights halve over 1 s", "fps 10": "10 images/s", "fps 5": "5 images/s", "fps 2": "2 images/s",
    "jpeg 10": "JPEG quality 10", "low light combo": "dim + noise + 10 images/s",
}


def run_dir(v: str, c: str) -> Path:
    return ROB / "stress" / f"{v}__{c.replace(' ', '_')}"


# ---------------------------------------------------------------- stress
def degrader(o: dict, cx: float, r: float):
    rng = np.random.default_rng(1)
    x = np.arange(1280, dtype=np.float32)
    ramp = 1 - o["s"] * np.clip((x - (cx - r)) / (2 * r), 0, 1) if "s" in o else None
    st = {"last": None, "out": None, "i": 0}

    def f(im):
        i = st["i"]
        st["i"] += 1
        if "h" in o and i % o["h"]:
            return st["out"]
        patch = im[300:500:4, 600:900:4].astype(np.int16)
        same = st["last"] is not None and np.abs(patch - st["last"]).mean() < .3
        if same and not ("f" in o or "st" in o):
            return st["out"]
        st["last"] = patch
        y = im.astype(np.float32)
        if "b" in o:
            y = cv2.GaussianBlur(y, (0, 0), o["b"])
        g = o.get("g", 1.)
        if "f" in o:
            g *= 1 + o["f"] * (np.sin(2 * np.pi * i / 300) - 1) / 2
        if "st" in o:
            g *= 1 - (1 - o["st"]) * np.clip((i - 675) / 30, 0, 1)
        if g != 1:
            y *= g
        if ramp is not None:
            y *= ramp[None, :, None]
        if "n" in o:
            y += (rng.normal(0, o["n"], y.shape[:2]).astype(np.float32)[..., None]
                  + rng.normal(0, o["n"] * .5, y.shape).astype(np.float32))
        y = np.clip(y + .5, 0, 255).astype(np.uint8)
        if "j" in o:
            y = cv2.imdecode(cv2.imencode(".jpg", y, [cv2.IMWRITE_JPEG_QUALITY, o["j"]])[1], 1)
        st["out"] = y
        return y
    return f


def _stress_job(a):
    v, c = a
    cv2.setNumThreads(3)
    L.OUT = run_dir(v, c)
    if (L.OUT / f"{v}_w2s_calibrated_cone.png").exists():
        return v, c, "cached"
    f = degrader(DEGRADATIONS[c], *CENTRE_X[v])

    def decode(cap, q, limit):
        cap.set(cv2.CAP_PROP_POS_FRAMES, START)
        n = 0
        while n < limit:
            ok, im = cap.read()
            if not ok:
                break
            im = f(im)
            if n == 700:
                L.OUT.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(L.OUT / "sample.png"), im)
            q.put(im)
            n += 1
        q.put(None)
        cap.release()

    L._decode = decode
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = L.run(limit=N_FRAMES, video=RECORDINGS[v][0], period_s=1000.)
        return v, c, "ok" if r == 0 else r
    except Exception as e:
        return v, c, "FAILED " + repr(e)[:200] + traceback.format_exc()[-300:]


def stress(workers: int = 6) -> None:
    jobs = [(v, c) for c in DEGRADATIONS for v in RECORDINGS]
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_stress_job, jobs):
            print(*r, flush=True)


# ---------------------------------------------------------------- score
def _load_run(v, c):
    p = run_dir(v, c)
    j = list(p.glob("*.json"))
    if not j:
        return None
    meta = json.loads(j[0].read_text(encoding="utf-8"))
    if meta["timing_ms"] is None:
        return None
    return dict(np.load(next(p.glob("*.npz")))), meta


def _jitter(x):
    y = np.where(np.isfinite(x), x, np.nanmean(x))
    return float(np.nanstd(y[15:-15] - np.convolve(y, np.ones(31) / 31, "valid")))


def score() -> dict:
    R = {}
    for v in RECORDINGS:
        b, _ = _load_run(v, "base")
        rv = b["rotvec"][G:]
        a = rv.sum(0) / np.linalg.norm(rv.sum(0))
        rate = lambda z: np.degrees(z["rotvec"] @ a) / 2
        wb = rate(b)
        s = slice(90, None)
        m1 = lambda x: np.convolve(x, np.ones(30) / 30, "valid")
        R[f"{v}|base"] = dict(mean_rate=float(wb[s].mean()), jitter=_jitter(wb[s]), alive=float(b["alive"][s].mean()))
        print(f"\n{v}: base mean {wb[s].mean():.4f} jitter {_jitter(wb[s]):.4f} tracked {b['alive'][s].mean():.0f}")
        shutil.copy(run_dir(v, "base") / "sample.png", ROB / f"sample_{v}.png")
        for c in DEGRADATIONS:
            if c == "base":
                continue
            g = _load_run(v, c)
            if g is None:
                print(f"  {c:16s} not done")
                continue
            z, j = g
            w = rate(z)
            ok = np.isfinite(w[s])
            lost = 100 * (1 - ok.mean())
            if ok.sum() < 60:
                R[f"{v}|{c}"] = dict(lost=lost)
                print(f"  {c:16s} LOST {lost:.0f}% of frames")
                continue
            d = w[s] - wb[s]
            off = np.hypot(z["cx"][s] - b["cx"][s], z["cy"][s] - b["cy"][s])
            rr = z["radius"][s] / b["radius"][s] - 1
            e = m1(np.where(ok, d, np.nan))
            e = e[np.isfinite(e)]
            r = R[f"{v}|{c}"] = dict(
                lost=lost, bias=100 * d[ok].mean() / wb[s].mean(),
                err1s=float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan,
                worst1s=float(np.abs(e).max()) if len(e) else np.nan,
                jitter=_jitter(w[s]), alive=float(z["alive"][s].mean()), alive_min=int(z["alive"][s].min()),
                centre=float(np.nanmedian(off)), radius=float(100 * np.nanmedian(rr)),
                ms=sum(q["mean_ms"] for q in j["timing_ms"]))
            print(f"  {c:16s} bias {r['bias']:+7.2f}%  1s-err {r['err1s']:.4f}  tracked {r['alive']:.0f}  "
                  f"centre {r['centre']:.2f}px  lost {lost:.1f}%")
    (ROB / "stress.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")
    return R


# ---------------------------------------------------------------- props
def props(v: str) -> list:
    """Image properties of the globe every 5 s, from the first frame and the next new image."""
    path, run, _ = RECORDINGS[v]
    z = np.load(run)
    cap = cv2.VideoCapture(str(path))
    yy, xx = np.mgrid[0:800, 0:1280].astype(np.float32)
    out, n, new, prev = [], 0, 0, None
    while True:
        ok, im = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        i = min(n, len(z["cx"]) - 1)
        if prev is not None and np.isfinite(z["cx"][i]):         # new image, rather than a repeated one
            cx, cy, r = int(z["cx"][i]), int(z["cy"][i]), int(.5 * z["radius"][i])
            new += np.abs(g[cy - r:cy + r, cx - r:cx + r] - prev[cy - r:cy + r, cx - r:cx + r]).mean() > .3
        prev = g
        s = n % 150
        if s == 0:
            base, bim, i0, done = g, im, n, False
        elif s < 5 and not done:
            d = g - base
            if np.abs(d).mean() > .3:
                done = True
                i = min(i0, len(z["cx"]) - 1)
                cx, cy, r = z["cx"][i], z["cy"][i], z["radius"][i]
                rr = np.hypot(xx - cx, yy - cy) / r
                inner, disc, ring, far = rr < .7, rr < .97, (rr > 1.06) & (rr < 1.3), rr > 1.15

                def noise(m):
                    x = d[m]
                    return 1.4826 * np.median(np.abs(x - np.median(x))) / 2 ** .5
                hp = base - cv2.GaussianBlur(base, (0, 0), 8)
                B, Gc, Rc = [bim[..., j][inner].astype(float).mean() for j in range(3)]
                lo = cv2.GaussianBlur(base, (0, 0), 12)
                X = np.c_[(xx[inner] - cx) / r, (yy[inner] - cy) / r, np.ones(inner.sum())]
                w, *_ = np.linalg.lstsq(X, lo[inner], rcond=None)
                hsv = cv2.cvtColor(bim, cv2.COLOR_BGR2HSV)
                gx = cv2.Sobel(base, cv2.CV_32F, 1, 0, ksize=3) / 8
                gy = cv2.Sobel(base, cv2.CV_32F, 0, 1, ksize=3) / 8
                corners = cv2.goodFeaturesToTrack(base.astype(np.uint8), 2000, .005, 10,
                                                  mask=(inner * 255).astype(np.uint8), blockSize=7)
                nz, tx = noise(inner), hp[inner].std()
                out.append(dict(
                    t=i0 / 30, globe=base[inner].mean(), bg=base[far].mean(), ring=base[ring].mean(),
                    clip=100 * (bim[disc].max(1) >= 250).mean(), crush_bg=100 * (base[far] <= 16).mean(),
                    R=Rc, G=Gc, B=B, sat=hsv[..., 1][inner].mean() / 2.55,
                    texture=tx, texture_rel=100 * tx / base[inner].mean(), noise_globe=nz, noise_bg=noise(far),
                    texture_clean=max(tx ** 2 - nz ** 2, 0) ** .5, grad=float(np.hypot(gx, gy)[inner].mean()),
                    shade_pct=100 * 2 * .7 * np.hypot(w[0], w[1]) / w[2],
                    corners=0 if corners is None else len(corners)))
        n += 1
    out = [{a: float(b) for a, b in o.items()} for o in out]
    res = dict(new_images_per_s=30 * new / (n - 1), samples=out)
    (ROB / f"props_{v}.json").write_text(json.dumps(res), encoding="utf-8")
    print(v, len(out), "samples, new images/s", round(res["new_images_per_s"], 2))
    for a in out[0]:
        x = np.array([o[a] for o in out])
        print(f"  {a:14s} mean {x.mean():8.2f}  sd {x.std():6.2f}  min {x.min():8.2f}  max {x.max():8.2f}")
    return out


# ---------------------------------------------------------------- illum
def illum(v: str) -> dict:
    """Lighting on the globe: average the globe-centred image over equal steps of rotation through one turn,
    so the surface pattern averages out and the lighting is left. Also the globe brightness every 1/3 s."""
    path, run, turn = RECORDINGS[v]
    z = np.load(run)
    cap = cv2.VideoCapture(str(path))
    rv = z["rotvec"]
    w = np.degrees(rv @ (lambda a: a / np.linalg.norm(a))(np.nansum(rv[G:], 0))) / 2
    th = np.cumsum(np.nan_to_num(w)) / 30
    yy, xx = np.mgrid[0:320, 0:320]
    inn = np.hypot(xx - 160, yy - 160) < 112
    acc, m, Gb, n, nxt = 0, 0, [], 0, 0
    while cap.grab():
        if n % 10 == 0:
            _, im = cap.retrieve()
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            i = min(n, len(z["cx"]) - 1)
            s = 160 / z["radius"][i]
            M = np.float32([[s, 0, 160 - s * z["cx"][i]], [0, s, 160 - s * z["cy"][i]]])
            d = cv2.warpAffine(g, M, (320, 320), flags=cv2.INTER_AREA).astype(np.float32)
            Gb.append(d[inn].mean())
            if n <= turn and th[min(n, len(th) - 1)] >= nxt:
                acc, m, nxt = acc + d, m + 1, nxt + 1.
        n += 1
    I = cv2.GaussianBlur(acc / m, (0, 0), 6)
    rr = np.hypot(xx - 160, yy - 160) / 160
    inner = rr < .7
    Gb = np.array(Gb)
    X = np.c_[(xx[inner] - 160) / 160, (yy[inner] - 160) / 160, np.ones(inner.sum())]
    b, *_ = np.linalg.lstsq(X, I[inner], rcond=None)
    r = dict(gradient_pct_across_inner=float(100 * 2 * .7 * np.hypot(b[0], b[1]) / b[2]),
             brightest_direction_deg=float(np.degrees(np.arctan2(-b[1], b[0]))),
             light_map_max_min_ratio=float(I[inner].max() / I[inner].min()),
             brightness_sd_pct=float(100 * Gb[30:].std() / Gb[30:].mean()),
             brightness_range_pct=float(100 * np.ptp(Gb[30:]) / Gb[30:].mean()))
    print(v, {a: round(q, 2) for a, q in r.items()})
    np.savez(ROB / f"illum_{v}.npz", I=I, G=Gb, t=np.arange(len(Gb)) / 3, disc=rr < 1)
    (ROB / f"illum_{v}.json").write_text(json.dumps(r), encoding="utf-8")
    return r


# ---------------------------------------------------------------- plot
def plot() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    V, col = tuple(RECORDINGS), ("C0", "C3")
    J = json.loads((ROB / "stress.json").read_text(encoding="utf-8"))
    P = {v: json.loads((ROB / f"props_{v}.json").read_text(encoding="utf-8")) for v in V}
    I = {v: json.loads((ROB / f"illum_{v}.json").read_text(encoding="utf-8")) for v in V}
    fig = plt.figure(figsize=(16, 13), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[1, .8, 2.1])
    for i, v in enumerate(V):
        im = cv2.imread(str(ROB / f"sample_{v}.png"))
        a = fig.add_subplot(gs[0, 2 * i])
        a.imshow(im[..., ::-1])
        a.axis("off")
        a.set_title(f"{v} (as recorded)", fontsize=10)
        z = np.load(ROB / f"illum_{v}.npz")
        m = np.where(z["disc"], z["I"], np.nan)
        rr = np.hypot(*(np.mgrid[0:320, 0:320] - 160)) / 160
        a = fig.add_subplot(gs[0, 2 * i + 1])
        q = a.imshow(m / np.nanmean(m[rr < .7]), vmin=.7, vmax=1.2, cmap="gray")
        a.axis("off")
        fig.colorbar(q, ax=a, shrink=.8)
        a.set_title(f"lighting on the globe, averaged over one turn\n"
                    f"slope across the inner disc {I[v]['gradient_pct_across_inner']:.0f}%", fontsize=9)
    a = fig.add_subplot(gs[1, :])
    for v, c in zip(V, col):
        z = np.load(ROB / f"illum_{v}.npz")
        a.plot(z["t"], z["G"], color=c, label=v)
    a.set(xlabel="seconds", ylabel="globe brightness (0–255)", ylim=(0, 255))
    a.grid(alpha=.3)
    a.legend(fontsize=9, loc="center right")
    a.set_title("Globe brightness over each recording (the steps in full_rotation are exposure changes)", fontsize=10)

    C = [c for c in DEGRADATIONS if c != "base"]
    ax = [fig.add_subplot(gs[2, :2]), fig.add_subplot(gs[2, 2:])]
    y = np.arange(len(C))[::-1]
    for i, (v, c) in enumerate(zip(V, col)):
        base = J[f"{v}|base"]["mean_rate"]
        for j, k in enumerate(C):
            r = J[f"{v}|{k}"]
            yy = y[j] + (.2 if i == 0 else -.2)
            e = 100 * r["err1s"] / base if "err1s" in r and np.isfinite(r["err1s"]) else None
            if e is None:
                ax[0].text(.21, yy, f"no usable rate ({r['lost']:.0f}% of frames lost)", color=c, fontsize=8, va="center")
            else:
                ax[0].barh(yy, e, height=.38, color=c, label=v if j == 0 else None)
                if r["lost"] > 1:
                    ax[0].text(e * 1.1, yy, f"{r['lost']:.0f}% of frames lost", color=c, fontsize=8, va="center")
            ax[1].barh(yy, r.get("alive", 0), height=.38, color=c)
    ax[0].set_xscale("log")
    ax[0].set_xlim(.2, 400)
    ax[0].axvline(3, color="k", ls="--", lw=.8)
    ax[0].text(3.1, len(C) - .35, "3%", fontsize=8)
    ax[0].set(yticks=y, xlabel="error of the 1 s rate against the undegraded run (% of mean rate, log scale)",
              title="Rate error when the same 45 s is degraded")
    ax[0].set_yticklabels([LABELS[k] for k in C])
    ax[0].legend(fontsize=9, loc="lower right")
    ax[1].set(yticks=y, xlabel="mean tracked points (of 300)", title="Points tracked")
    ax[1].set_yticklabels([])
    for a in ax:
        a.grid(alpha=.3, axis="x")
    fig.savefig(LOOK / "lighting_robustness.png", dpi=100)
    plt.close(fig)

    keys = ("globe", "bg", "R", "G", "B", "clip", "crush_bg", "texture_clean", "texture_rel", "noise_globe",
            "grad", "corners", "sat")
    prop = {v: {**{k: float(np.mean([o[k] for o in P[v]["samples"]])) for k in keys},
                "new_images_per_s": P[v]["new_images_per_s"], **I[v]} for v in V}
    errs = {k: 100 * J[k]["err1s"] / J[k.split("|")[0] + "|base"]["mean_rate"] for k in J if "err1s" in J[k]}
    (LOOK / "lighting_robustness.json").write_text(
        json.dumps(dict(properties=prop, rate_error_1s_pct=errs, degraded=J), indent=1), encoding="utf-8")
    for v in V:
        p = prop[v]
        print(f"{v}: globe brightness {p['globe']:.0f}, noise {p['noise_globe']:.2f}, new images/s "
              f"{p['new_images_per_s']:.1f}, lighting slope {p['gradient_pct_across_inner']:.0f}%")
    print({k: round(e, 1) for k, e in errs.items()})


def main(argv) -> int:
    steps = argv[1:] or ["plot"]
    if steps == ["all"]:
        steps = ["stress", "score", "props", "illum", "plot"]
    ROB.mkdir(parents=True, exist_ok=True)
    for s in steps:
        if s == "stress":
            stress()
        elif s == "score":
            score()
        elif s in ("props", "illum"):
            for v in RECORDINGS:
                (props if s == "props" else illum)(v)
        elif s == "plot":
            plot()
        else:
            print("unknown step", s)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
