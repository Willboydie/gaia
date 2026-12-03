"""Interactive tracker test: a synthetic AO follows the mouse.

    python tests/tracker_test_synthetic.py

Mouse        move the AO
Up / Right   bigger          Down / Left   smaller
r            reset tracker (forces a fresh detection)
space        pause           q / Esc       quit
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from image_segmentation.tracker import AOTracker  # noqa: E402

# ---------------------------------------------------------------- settings
WIDTH, HEIGHT = 1280, 720          # frame size
RADIUS = 150                       # starting AO radius (px)
RADIUS_STEP = 10                   # px per arrow-key press
ASPECT = 1.0                       # AO width / height (1 = circle)

BG_COLOUR = (140, 135, 130)        # background, BGR
BG_TEXTURE = True                  # random blocky texture on the background
AO_COLOUR = (180, 90, 20)          # AO base colour, BGR (blue-ish globe)
AO_TEXTURE_COLOUR = (40, 140, 60)  # 'continents' / clouds on the AO, BGR
AO_TEXTURE = True                  # draw texture blobs on the AO
NOISE = 8                          # camera noise (std of Gaussian, grey levels; 0 = off)
SEED = 0
# --------------------------------------------------------------------------

# arrow-key codes from cv2.waitKeyEx (Linux / Windows / macOS)
UP = {65362, 2490368, 63232}
DOWN = {65364, 2621440, 63233}
LEFT = {65361, 2424832, 63234}
RIGHT = {65363, 2555904, 63235}


def make_background(rng):
    bg = np.full((HEIGHT, WIDTH, 3), BG_COLOUR, np.uint8)
    if BG_TEXTURE:
        tex = cv2.resize(rng.integers(-25, 25, (HEIGHT // 40, WIDTH // 40, 1)).astype(np.int16),
                         (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)[..., None]
        bg = np.clip(bg.astype(np.int16) + tex, 0, 255).astype(np.uint8)
    return bg


def make_ao_texture(rng, size=512):
    """Square texture for the AO surface (base colour + random blobs)."""
    tex = np.full((size, size, 3), AO_COLOUR, np.uint8)
    if AO_TEXTURE:
        for _ in range(25):
            c = tuple(int(v) for v in rng.integers(0, size, 2))
            axes = tuple(int(v) for v in rng.integers(15, 70, 2))
            cv2.ellipse(tex, c, axes, float(rng.integers(0, 180)), 0, 360, AO_TEXTURE_COLOUR, -1)
        tex = cv2.GaussianBlur(tex, (0, 0), 2)
    return tex


def render(bg, ao_tex, centre, radius, rng):
    """Frame with the AO at `centre`; also returns the true ellipse."""
    frame = bg.copy()
    axes = (int(radius * ASPECT), int(radius))
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.ellipse(mask, centre, axes, 0, 0, 360, 255, -1)
    x, y = centre
    tex = cv2.resize(ao_tex, (2 * axes[0] + 1, 2 * axes[1] + 1))
    # paste the texture under the mask (clipped to the frame)
    x0, y0 = x - axes[0], y - axes[1]
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1, fy1 = min(WIDTH, x0 + tex.shape[1]), min(HEIGHT, y0 + tex.shape[0])
    if fx1 > fx0 and fy1 > fy0:
        t = tex[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
        m = mask[fy0:fy1, fx0:fx1] > 0
        frame[fy0:fy1, fx0:fx1][m] = t[m]
    if NOISE:
        frame = np.clip(frame + rng.normal(0, NOISE, frame.shape), 0, 255).astype(np.uint8)
    return frame, ((float(x), float(y)), (2.0 * axes[0], 2.0 * axes[1]), 0.0)


def draw(frame, mask, ell, true_ell, ms, mode):
    vis = frame.copy()
    m = mask > 0
    vis[m] = (0.6 * vis[m] + (0, 100, 0)).astype(np.uint8)
    if ell is not None:
        cv2.ellipse(vis, ell, (0, 255, 0), 2)
        err = np.hypot(ell[0][0] - true_ell[0][0], ell[0][1] - true_ell[0][1])
    else:
        err = float("nan")
    cv2.drawMarker(vis, tuple(int(v) for v in true_ell[0]), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
    text = f"{ms:5.1f} ms  centre err {err:5.1f} px  {mode}"
    cv2.rectangle(vis, (0, 0), (11 * len(text), 30), (0, 0, 0), -1)
    cv2.putText(vis, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def main():
    rng = np.random.default_rng(SEED)
    bg, ao_tex = make_background(rng), make_ao_texture(rng)
    state = {"centre": (WIDTH // 2, HEIGHT // 2)}
    radius = RADIUS

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_MOUSEMOVE:
            state["centre"] = (x, y)

    win = "synthetic tracker test  (mouse = move, arrows = size, r = reset, q = quit)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    tracker = AOTracker()
    paused = False
    while True:
        if not paused:
            frame, true_ell = render(bg, ao_tex, state["centre"], radius, rng)
            t = time.perf_counter()
            mask, ell = tracker.update(frame)
            ms = 1000 * (time.perf_counter() - t)
            cv2.imshow(win, draw(frame, mask, ell, true_ell, ms, getattr(tracker, "mode", "")))
        key = cv2.waitKeyEx(1)
        if key in (ord("q"), 27):
            break
        if key in UP or key in RIGHT:
            radius = min(radius + RADIUS_STEP, min(WIDTH, HEIGHT))
        elif key in DOWN or key in LEFT:
            radius = max(radius - RADIUS_STEP, 10)
        elif key == ord("r"):
            tracker = AOTracker()
        elif key == ord(" "):
            paused = not paused
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()