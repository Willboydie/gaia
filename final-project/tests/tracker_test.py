import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from image_segmentation.tracker import AOTracker  # noqa: E402


def draw(frame, mask, ell, ms, mode):
    vis = frame.copy()
    m = mask > 0
    vis[m] = (0.6 * vis[m] + (0, 100, 0)).astype(np.uint8)          # green tint
    if ell is not None:
        cv2.ellipse(vis, ell, (0, 255, 0), 2)                          # outline
        cx, cy = map(int, ell[0])
        cv2.drawMarker(vis, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)   # centre
    text = f"{ms:.1f} ms  {mode}"
    cv2.rectangle(vis, (0, 0), (12 * len(text), 30), (0, 0, 0), -1)
    cv2.putText(vis, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


tracker = AOTracker()
cap = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else 0)   # video path, or webcam
paused = False
while True:
    if not paused:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.perf_counter()
        mask, ell = tracker.update(frame)
        ms = 1000 * (time.perf_counter() - t)
        mode = tracker.mode.name
        if tracker.support is not None:
            mode += f" ({tracker.support:.2f})"
        print(f"{ms:.1f} ms  {mode}")
        vis = draw(frame, mask, ell, ms, mode)
        scale = min(1.0, 1280 / vis.shape[1])                          # fit on screen
        cv2.imshow("AO tracker  (space = pause, q = quit)", cv2.resize(vis, None, fx=scale, fy=scale))
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" "):
        paused = not paused

cap.release()
cv2.destroyAllWindows()