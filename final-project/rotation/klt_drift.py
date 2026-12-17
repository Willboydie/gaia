"""Track the same corners with KLT steps of different lengths over one full turn.

Run from final-project/:  python -m rotation.klt_drift full_rotation   (or orange_floor6_full)

The turn is cut into 2 s batches. Each batch detects up to 300 corners on the inner disc of its first
frame, then tracks them three ways:
  C: chained 1-frame KLT steps (60 of them),
  D: a direct KLT step from the first frame to each later frame,
  E: chained steps of 1, 2, 5, 10, 20, 30 and 60 frames, ending at the batch's last frame.
One Kabsch rotation per batch and step length (`ends`) gives the full-turn angle for that step length.
Writes out/lookback/klt_drift_<video>.npz, which klt_drift_figure.py plots. Takes several minutes.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

import rotation.lookback as L
from rotation.lookback import _flow, _decompose, _inside
from rotation.compare_trackers import Globe, lift, kabsch, rays

HERE = Path(__file__).resolve().parent
LOOK = HERE / "out" / "lookback"
VIDEOS = HERE.parent.parent / "videos"
# video, pipeline run (cone-fit centre, calibrated camera), frames in one turn (similarity period x 30 fps)
RUNS = {
    "full_rotation": (VIDEOS / "full_rotation.mp4", LOOK / "full_rotation_w2s_calibrated_cone.npz", 13943),
    "orange_floor6_full": (VIDEOS / "orange_floor6_full.mp4", LOOK / "orange_floor6_full_w2s_calibrated_cone.npz", 12761),
}
K = 60
STEPS = (1, 2, 5, 10, 20, 30, 60)


def main(v: str) -> None:
    path, f, turn = RUNS[v]
    cv2.setNumThreads(8)
    z = np.load(f)
    cal = L._camera("calibrated", 1280, 800)
    rv = z["rotvec"][60:turn]
    ax = np.nansum(rv, 0)
    ax /= np.linalg.norm(ax)

    def globe(i):
        c = np.array([z["cx"][i], z["cy"][i]], float)
        r = float(z["radius"][i])
        al = np.arctan(r / cal.K[0, 0])
        inner = np.zeros((800, 1280), np.uint8)
        cv2.circle(inner, tuple(int(round(q)) for q in c), int(L.INNER * r), 255, -1)
        return Globe(inner, rays(c[None], cal)[0] / np.sin(al), c, r, inner)

    def rot(p, q, g0, g1):
        a, b = lift(p.astype(float), g0, cal), lift(q.astype(float), g1, cal)
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        if ok.sum() < 3:
            return np.full(3, np.nan)
        A, t = _decompose(kabsch(a[ok], b[ok]))
        return np.degrees(A * t)

    def patch(im, p):
        return cv2.getRectSubPix(im, (21, 21), (float(p[0]), float(p[1]))).astype(np.float32)

    def ncc(a, b):
        a = a - a.mean()
        b = b - b.mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))

    cap = cv2.VideoCapture(str(path))
    ok, im = cap.read()
    last = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    W, rep, t0 = [], [], time.time()
    for s in range(0, turn - K + 1, K):
        G = [last]
        for _ in range(K):
            ok, im = cap.read()
            G.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        last = G[-1]
        gl = [globe(s + i) for i in range(K + 1)]
        P0 = L._corners(G[0], gl[0], 300, np.empty((0, 2)))
        n = len(P0)
        rep.append([float(np.abs(G[i + 1][100:500:3, 500:950:3].astype(int) - G[i][100:500:3, 500:950:3]).mean())
                    for i in range(K)])
        C = np.full((K + 1, 300, 2), np.nan, np.float32)
        D = C.copy()
        C[0, :n] = D[0, :n] = P0
        live = np.ones(n, bool)
        step = np.zeros(3)
        for k in range(1, K + 1):
            p, o = _flow(G[k - 1], G[k], np.nan_to_num(C[k - 1, :n], nan=-99))
            live &= o
            C[k, :n][live] = p[live]
            step += rot(C[k - 1, :n][live], C[k, :n][live], gl[k - 1], gl[k])
            p, o = _flow(G[0], G[k], P0)
            D[k, :n][o] = p[o]
        E = {}
        for h in STEPS:
            q = P0.copy()
            a = np.ones(n, bool)
            for k in range(h, K + 1, h):
                q, o = _flow(G[k - h], G[k], q)
                a &= o
            q[~a] = np.nan
            E[h] = q
        good = np.isfinite(C[K, :n]).all(1) & np.isfinite(D[K, :n]).all(1) & _inside(np.nan_to_num(D[K, :n]), gl[K])
        for h in STEPS:
            good &= np.isfinite(E[h]).all(1)
        NC = np.full((300, 2), np.nan)
        for i in np.flatnonzero(good):
            a = patch(G[0], P0[i])
            NC[i] = ncc(a, patch(G[K], C[K, i])), ncc(a, patch(G[K], D[K, i]))
        W.append(dict(s=s, C=C, D=D, good=np.r_[good, np.zeros(300 - n, bool)], n=n, live=int(live.sum()),
                      dlive=int(np.isfinite(D[K, :n]).all(1).sum()), step=step,
                      ends=np.array([rot(P0[good], E[h][good], gl[0], gl[K]) for h in STEPS]), ncc=NC))
    A = {k: np.array([w[k] for w in W]) for k in W[0]}
    np.savez(LOOK / f"klt_drift_{v}.npz", ax=ax, rep=np.array(rep), steps=STEPS, **A)
    T = turn / (len(W) * K)
    print(v, len(W), "batches", round(time.time() - t0), "s")
    print("  full turn, per-frame Kabsch summed:", round((A["step"] @ ax).sum() * T, 2))
    for j, h in enumerate(STEPS):
        print("  KLT step", h, "frames, one Kabsch per 2 s:", round((A["ends"][:, j] @ ax).sum() * T, 2))


if __name__ == "__main__":
    main(sys.argv[1])
