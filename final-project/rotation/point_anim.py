#!/usr/bin/env python3
"""Draw the first 300 frames of the 2 s lookback.

Grey points stay. A point dropped because the flow failed or it left the inner
disc is red, and the corner born in its slot is green. The Kabsch fit is
skipped: it does not move the points.

From final-project/:

    C:\\Users\\Admin\\miniconda3\\python.exe -m rotation.point_anim
"""
from __future__ import annotations

import os
import threading
from queue import Queue

_CORES = os.cpu_count() or 1
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, str(_CORES))

import cv2
import numpy as np

cv2.setUseOptimized(True)
cv2.setNumThreads(_CORES)

from rotation.lookback import (  # noqa: E402
    N_POINTS,
    OUT,
    PREFETCH,
    VIDEO,
    _corners,
    _decode,
    _flow_from,
    _globe_fast,
    _inside,
)
from rotation.time_budget import FOCAL, AOTracker, Calib  # noqa: E402

LIMIT = 300
FPS_OUT = 10.0
GREY = (170, 170, 170)
RED = (40, 40, 220)
GREEN = (40, 190, 60)
EDGE = (0, 0, 0)


def _dot(image, xy, color, radius):
    if not np.all(np.isfinite(xy)):
        return
    centre = (int(round(float(xy[0]))), int(round(float(xy[1]))))
    cv2.circle(image, centre, radius + 1, EDGE, -1, lineType=cv2.LINE_AA)
    cv2.circle(image, centre, radius, color, -1, lineType=cv2.LINE_AA)


def _legend(image, t, n_grey):
    cv2.rectangle(image, (12, 12), (430, 108), (0, 0, 0), -1)
    cv2.putText(image, f"frame {t} / {LIMIT - 1}", (24, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.circle(image, (32, 62), 5, GREY, -1, lineType=cv2.LINE_AA)
    cv2.putText(image, f"tracked ({n_grey})", (46, 67),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.circle(image, (200, 62), 6, RED, -1, lineType=cv2.LINE_AA)
    cv2.putText(image, "dropped", (214, 67),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 255), 1, cv2.LINE_AA)
    cv2.circle(image, (32, 88), 6, GREEN, -1, lineType=cv2.LINE_AA)
    cv2.putText(image, "added", (46, 93),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 230, 170), 1, cv2.LINE_AA)


def run() -> int:
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        print(f"cannot open {VIDEO}", flush=True)
        return 1
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    gap = max(1, int(round(2.0 * fps)))
    nslots = gap + 1
    calib = Calib(np.array([[FOCAL, 0, width / 2], [0, FOCAL, height / 2], [0, 0, 1.0]]))

    frames = Queue(maxsize=PREFETCH)
    threading.Thread(target=_decode, args=(cap, frames, LIMIT), daemon=True).start()

    xy = np.full((N_POINTS, 2), np.nan, np.float32)
    hist = np.full((N_POINTS, nslots, 2), np.nan, np.float32)
    birth = np.full(N_POINTS, -1, np.int32)
    used = np.zeros(N_POINTS, bool)
    ring_grey: list = [None] * nslots
    ring_globe: list = [None] * nslots
    tracker = AOTracker()

    out = OUT / f"{VIDEO.stem}_w2s_points_f{LIMIT}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS_OUT, (width, height))
    if not writer.isOpened():
        print(f"cannot open writer {out}", flush=True)
        return 1

    done = 0
    while done < LIMIT:
        image = frames.get()
        if image is None:
            break
        t = done
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask, ell = tracker.update(image)
        globe = _globe_fast(ell, mask, image, calib)
        now = t % nslots
        drop_i = np.empty(0, np.int64)
        new_i = np.empty(0, np.int64)
        snap_xy = None
        snap_used = None

        if t == 0 and globe is not None:
            found = _corners(grey, globe, N_POINTS, np.empty((0, 2)))
            take = min(len(found), N_POINTS)
            used[:take] = True
            birth[:take] = 0
            xy[:take] = found[:take]
            hist[:take, 0] = found[:take]
        elif t > 0 and globe is not None:
            if t < gap:
                eligible = used & (birth == 0)
                ref = 0
            else:
                eligible = used & (birth <= (t - gap))
                ref = t - gap
            young = used & ~eligible
            ok_all = np.zeros(N_POINTS, bool)
            ref_slot = ref % nslots
            _flow_from(xy, hist, ok_all, np.flatnonzero(eligible),
                       ring_grey[ref_slot], grey, ref_slot, now)
            if young.any():
                prev = (t - 1) % nslots
                _flow_from(xy, hist, ok_all, np.flatnonzero(young),
                           ring_grey[prev], grey, prev, now)

            finite = ok_all & np.all(np.isfinite(xy), axis=1)
            inside = np.zeros(N_POINTS, bool)
            inside[finite] = _inside(xy[finite], globe)
            failed = used & ~finite
            left = used & finite & ~inside
            snap_xy = xy.copy()
            snap_used = used.copy()
            retire = (failed | left) & used
            drop_i = np.flatnonzero(retire)
            n_new = int(retire.sum())
            used[retire] = False
            birth[retire] = -1
            stay = xy[used]
            found = _corners(grey, globe, n_new, stay)
            free = np.flatnonzero(~used)
            take = min(len(found), len(free))
            if take:
                dest = free[:take]
                used[dest] = True
                birth[dest] = t
                xy[dest] = found[:take]
                hist[dest, now] = found[:take]
                new_i = dest.copy()

        vis = image.copy()
        if t == 0:
            snap_xy = xy
            snap_used = used
        dropped = set(drop_i.tolist())
        if snap_xy is not None:
            for i in np.flatnonzero(snap_used):
                if i in dropped:
                    continue
                _dot(vis, snap_xy[i], GREY, 4)
        for i in new_i:
            _dot(vis, xy[i], GREEN, 7)
        for i in drop_i:
            _dot(vis, snap_xy[i], RED, 7)
        n_grey = int(snap_used.sum()) - len(drop_i) if snap_used is not None else 0
        _legend(vis, t, n_grey)
        writer.write(vis)

        ring_grey[now] = grey
        ring_globe[now] = globe
        done = t + 1
        if done % 50 == 0 or done == LIMIT:
            print(f"  frame {done}/{LIMIT}", flush=True)

    writer.release()
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
