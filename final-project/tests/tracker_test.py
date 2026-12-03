import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from image_segmentation.tracker import AOTracker  # noqa: E402

tracker = AOTracker()
cap = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else 0)   # video path, or webcam
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = time.perf_counter()
    mask, ell = tracker.update(frame)
    print(f"{1000 * (time.perf_counter() - t):.1f} ms")