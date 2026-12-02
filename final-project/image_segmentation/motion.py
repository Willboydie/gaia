"""
Motion prior for a STATIC camera: where in the image does something change?

The AO rotates (its surface texture moves) and swings (its outline moves);
the building does not. So per-pixel temporal variation over a set of frames
highlights the AO whatever it looks like - no colour assumptions.

    from image_segmentation.motion import motion_prior
    prior = motion_prior(frames)                # list of BGR frames
    mask = segment(frame, prior=prior)

    mp = MotionPrior(window=30, every=5)        # streaming / real-time use
    for frame in video:
        mask = segment(frame, prior=mp.update(frame))

Limits: a featureless AO that does not swing produces no motion inside (only
at moving edges, if any); moving people / flicker add false motion; the
camera MUST be static (or stabilised first).
"""
from collections import deque

import cv2
import numpy as np

MAX_SIDE = 320       # work at low resolution (fast, and suppresses noise)
MIN_STD = 4.0        # grey levels: variation below this counts as noise
FILL_THRESH = 0.3    # normalised variation above this seeds the filled region


def _prep(frame: np.ndarray, s: float) -> np.ndarray:
    g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
    g = cv2.GaussianBlur(g.astype(np.float32), (3, 3), 0)
    return g - np.median(g)      # remove global brightness changes (flicker / AE)


def motion_prior(frames, out_shape=None) -> np.ndarray:
    """HxW float32 map in [0,1] (at the frames' resolution, or out_shape).

    frames: >= 3 BGR or grey frames from a static camera, ideally spread over
    a good part of a rotation."""
    frames = list(frames)
    if len(frames) < 3:
        raise ValueError("need at least 3 frames")
    H, W = frames[0].shape[:2]
    s = min(1.0, MAX_SIDE / max(H, W))
    stack = np.stack([_prep(f, s) for f in frames])
    med = np.median(stack, axis=0)
    # robust temporal variation: mean absolute deviation from the median
    v = np.mean(np.abs(stack - med), axis=0)
    v = v / max(np.percentile(v, 99), MIN_STD)
    v = np.clip(cv2.GaussianBlur(v, (0, 0), 1.5), 0, 1)

    # fill: the AO interior may move less than its outline (low texture)
    seed = (v > FILL_THRESH).astype(np.uint8)
    k = max(3, int(0.03 * min(v.shape)) | 1)
    seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cnts, _ = cv2.findContours(seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(seed)
    if cnts:
        big = max(cnts, key=cv2.contourArea)
        cv2.drawContours(filled, [cv2.convexHull(big)], -1, 1, -1)
    p = np.maximum(v, 0.7 * filled.astype(np.float32))

    oh, ow = out_shape if out_shape is not None else (H, W)
    return cv2.resize(p, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)


class MotionPrior:
    """Streaming version: keeps the last `window` sampled frames (one every
    `every` frames) and returns an up-to-date prior (None until warmed up)."""

    def __init__(self, window: int = 30, every: int = 5, recompute: int = 10):
        self.buf = deque(maxlen=window)
        self.every, self.recompute = every, recompute
        self.i, self.n_added, self.map = 0, 0, None

    def update(self, frame: np.ndarray):
        if self.i % self.every == 0:
            self.buf.append(frame)
            self.n_added += 1
            if len(self.buf) >= 3 and (self.map is None or self.n_added % self.recompute == 0):
                self.map = motion_prior(self.buf)
        self.i += 1
        return self.map


def sample_frames(video: str, n: int = 40):
    """n frames spread evenly over a video file (for motion_prior)."""
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if total > 0:
        for idx in np.linspace(0, total - 1, min(n, total)).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, f = cap.read()
            if ok:
                frames.append(f)
    if len(frames) < 3:  # seeking unsupported: read sequentially
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frames = []
        while len(frames) < n:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
    cap.release()
    return frames
