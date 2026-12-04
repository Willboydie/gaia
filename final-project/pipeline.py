#!/usr/bin/env python3
"""COMP0241 final project: Tasks 1 and 2, start to finish, on one input.

Inputs (pick one):
    python pipeline.py VIDEO               a video file
    python pipeline.py 0                   a webcam (its index)
    python pipeline.py --synthetic         a synthetic AO with a known position
    python pipeline.py IMAGE               one image (a dataset image is scored
                                           against its mask if one is found)
    python pipeline.py --dataset [ROOT]    one random image from the dataset

Add --show to watch it live, as in the tracker tests:
    space = pause, q / Esc = quit, r = reset the tracker;
    synthetic + --show: the AO follows the mouse, arrow keys change its size.
    (Without --show the synthetic AO swings on its own, for --max-frames frames.)

Task 1  Segment the AO. On frames (video, webcam, synthetic), AOTracker runs the
        full CombinedSegmenter once, then follows the AO with the cheap edge
        tracker, re-detecting if it is lost. On an image, segment() runs the full
        segmenter.
Task 2  Centroid of each mask (task2.mean_centroid), plus the fitted ellipse's
        centre. On frames: the centroid's path over time and its swing (std,
        peak-to-peak and dominant period of x and y).
Checks  Wherever the truth is known (synthetic AO, dataset mask), the mask's IoU
        and the centroid's error in px are reported too.

Outputs in --out (default results/pipeline/<input name>/):
  task1/masks/*.png     masks, once a second (--mask-every)
  task1/overlay.mp4     mask, ellipse and centroid on every frame (--overlay)
  task1/panel.png       image | overlay | mask (image input)
  task2/trajectory.csv  one row per processed frame
  task2/trajectory.png  centroid vs time, and its path in the image
  summary.json          the headline numbers
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import segmentation_test as segtest  # noqa: E402  (iou, save_panel, DEFAULT_DATASET)
import tracker_test_synthetic as syn  # noqa: E402  (render, textures, key codes)
from image_segmentation.dataset import find_pairs, group_of, list_images  # noqa: E402
from image_segmentation.main import segment  # noqa: E402
from image_segmentation.ransac import Ellipse  # noqa: E402
from image_segmentation.tracker import AOTracker  # noqa: E402
from task2.main import moments_centroid  # noqa: E402

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
COLUMNS = ["frame", "t", "mode", "x", "y", "ell_cx", "ell_cy", "ell_w", "ell_h", "ell_angle",
           "iou", "err_px"]
WIN = "AO pipeline  (space = pause, r = reset, q = quit)"


# ====================================================================== setup
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("input", nargs="?", help="video, webcam index, or image")
    ap.add_argument("--synthetic", action="store_true", help="synthetic AO (known truth)")
    ap.add_argument("--dataset", nargs="?", const=segtest.DEFAULT_DATASET, default=None,
                    help="run on ONE random dataset image (default root %(const)s)")
    ap.add_argument("--group", default=None, help="with --dataset: Easy, Medium or Hard")
    ap.add_argument("--seed", type=int, default=None, help="with --dataset: which random image")
    ap.add_argument("--gt", default=None, help="ground-truth mask for an image input")
    ap.add_argument("--show", action="store_true", help="display live, as in the tracker tests")
    ap.add_argument("--out", default=None, help="output folder (default results/pipeline/<name>)")
    ap.add_argument("--every", type=int, default=1, help="measure every n-th frame (tracking sees all)")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="stop after this many frames (0 = all; synthetic without --show: 300)")
    ap.add_argument("--mask-every", type=float, default=1.0,
                    help="save a mask every this many seconds (0 = none)")
    ap.add_argument("--overlay", action="store_true", help="write task1/overlay.mp4")
    a = ap.parse_args(argv)
    if sum([a.input is not None, a.synthetic, a.dataset is not None]) != 1:
        ap.error("give exactly one input: a path / webcam index, --synthetic, or --dataset")
    if a.every < 1:
        ap.error("--every must be >= 1")
    return a


def to_json(x):
    """json.dump fallback for numpy values."""
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


# ===================================================================== sources
class VideoSource:
    """A video file, or a webcam by index. Truth is unknown."""

    def __init__(self, src: str):
        self.cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
        if not self.cap.isOpened():
            sys.exit(f"cannot open {src}")
        self.name = f"webcam{src}" if src.isdigit() else Path(src).stem
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 30.0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.n_total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None

    def read(self, i):
        ok, frame = self.cap.read()
        return (frame, None) if ok else (None, None)

    def attach(self, win): pass

    def key(self, k): pass

    def close(self):
        self.cap.release()


class SyntheticSource:
    """tests/tracker_test_synthetic's AO, with its true ellipse as the truth.
    With a window it follows the mouse (arrows = size); without one it swings."""

    def __init__(self, interactive: bool):
        self.rng = np.random.default_rng(syn.SEED)
        self.bg, self.tex = syn.make_background(self.rng), syn.make_ao_texture(self.rng)
        self.interactive = interactive
        self.centre, self.radius = (syn.WIDTH // 2, syn.HEIGHT // 2), syn.RADIUS
        self.name, self.fps, self.size, self.n_total = "synthetic", 30.0, (syn.WIDTH, syn.HEIGHT), None

    def read(self, i):
        if not self.interactive:                       # pendulum-like swing, 4 s and 2 s
            t = i / self.fps
            self.centre = (int(syn.WIDTH / 2 + 0.25 * syn.WIDTH * np.sin(2 * np.pi * t / 4)),
                           int(syn.HEIGHT / 2 + 0.05 * syn.HEIGHT * np.sin(2 * np.pi * t / 2)))
        frame, true_ell = syn.render(self.bg, self.tex, self.centre, self.radius, self.rng)
        return frame, true_ell

    def attach(self, win):
        def on_mouse(event, x, y, flags, _):
            if event == cv2.EVENT_MOUSEMOVE:
                self.centre = (int(x / self.view_scale), int(y / self.view_scale))
        self.view_scale = 1.0
        cv2.setMouseCallback(win, on_mouse)

    def key(self, k):
        if k in syn.UP or k in syn.RIGHT:
            self.radius = min(self.radius + syn.RADIUS_STEP, min(syn.WIDTH, syn.HEIGHT))
        elif k in syn.DOWN or k in syn.LEFT:
            self.radius = max(self.radius - syn.RADIUS_STEP, 10)

    def close(self): pass


# ===================================================================== Task 2
def centroid(mask: np.ndarray):
    """task2.mean_centroid, or None when the mask is empty."""
    return moments_centroid(mask) if mask.any() else None


def measure_row(mask, ell, truth=None) -> dict:
    """Task 2 numbers for one frame; IoU and centroid error if the truth is known.
    truth: the true ellipse (synthetic) or a ground-truth mask (dataset)."""
    row = dict.fromkeys(COLUMNS[3:], np.nan)
    c = centroid(mask)
    if c is not None:
        row["x"], row["y"] = c
    if ell is not None:
        (cx, cy), (w, h), ang = ell
        row.update(ell_cx=cx, ell_cy=cy, ell_w=w, ell_h=h, ell_angle=ang)
    if truth is not None:
        gt = truth if isinstance(truth, np.ndarray) else \
            Ellipse.fill(truth, mask.shape).astype(np.uint8) * 255
        row["iou"] = segtest.iou(mask, gt)
        tc = centroid(gt)
        if c is not None and tc is not None:
            row["err_px"] = float(np.hypot(c[0] - tc[0], c[1] - tc[1]))
    return row


def dominant_period(d: np.ndarray, fps: float):
    """Strongest period in a signal (zero-padded, Hann-windowed FFT, parabolic peak).
    Ignores periods longer than about 2/3 of the clip."""
    nfft = 8 * int(2 ** np.ceil(np.log2(len(d))))
    P = np.abs(np.fft.rfft(d * np.hanning(len(d)), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / fps)
    lo = max(1, int(1.5 * nfft / len(d)))
    j = lo + int(np.argmax(P[lo:]))
    if 0 < j < len(P) - 1:
        a, b, c = np.log(P[j - 1:j + 2] + 1e-30)
        j = j + 0.5 * (a - c) / (a - 2 * b + c)
    fj = j * f[1]
    return float(1 / fj) if fj > 0 else None


def swing_stats(rows, fps_sampled: float) -> dict:
    stats = {"n_frames": len(rows), "n_missing": int(sum(not np.isfinite(r["x"]) for r in rows))}
    for k in ("x", "y"):
        v = np.array([r[k] for r in rows], float)
        ok = np.isfinite(v)
        if ok.sum() < 2:
            continue
        idx = np.arange(len(v))
        v = np.interp(idx, idx[ok], v[ok])              # fill gaps where the AO was lost
        d = v - v.mean()
        stats[f"{k}_mean_px"] = float(v.mean())
        stats[f"{k}_std_px"] = float(d.std())
        stats[f"{k}_p2p_px"] = float(np.ptp(d))
        if len(d) >= 16:
            stats[f"{k}_period_s"] = dominant_period(d, fps_sampled)
    for k in ("iou", "err_px"):                         # only when the truth is known
        v = np.array([r[k] for r in rows], float)
        if np.isfinite(v).any():
            stats[f"{k}_mean"] = float(np.nanmean(v))
            stats[f"{k}_median"] = float(np.nanmedian(v))
            stats[f"{k}_worst"] = float(np.nanmin(v) if k == "iou" else np.nanmax(v))
    return stats


def plot_trajectory(rows, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array([r["t"] for r in rows], float)
    x = np.array([r["x"] for r in rows], float)
    y = np.array([r["y"] for r in rows], float)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    a1.plot(t, x - np.nanmean(x), label="x")
    a1.plot(t, y - np.nanmean(y), label="y")
    a1.set(xlabel="time (s)", ylabel="offset from mean (px)", title="Centroid vs time")
    a1.grid(alpha=0.3)
    a1.legend()
    sc = a2.scatter(x, y, c=t, s=6, cmap="viridis")
    a2.plot(x, y, lw=0.5, c="grey", alpha=0.5)
    a2.set(xlabel="x (px)", ylabel="y (px)", title="Centroid path (image)")
    a2.invert_yaxis()                                   # image coordinates: y down
    a2.set_aspect("equal", adjustable="datalim")
    fig.colorbar(sc, ax=a2, label="time (s)")
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_task2(rows, fps_sampled: float, out: Path, title: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "trajectory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    if any(np.isfinite(r["x"]) for r in rows):
        plot_trajectory(rows, out / "trajectory.png", title)
    return swing_stats(rows, fps_sampled)


# ===================================================================== drawing
def draw(frame, mask, ell, row, text, truth=None):
    """Green = mask and fitted ellipse, red cross = centroid,
    red outline + white cross = truth (when known)."""
    vis = frame.copy()
    m = mask > 0
    vis[m] = (0.6 * vis[m] + (0, 100, 0)).astype(np.uint8)
    if ell is not None:
        cv2.ellipse(vis, ell, (0, 255, 0), 2)
    if truth is not None:
        gt = truth if isinstance(truth, np.ndarray) else \
            Ellipse.fill(truth, mask.shape).astype(np.uint8) * 255
        cnts, _ = cv2.findContours((gt > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 0, 255), 2)
        tc = centroid(gt)
        if tc is not None:
            cv2.drawMarker(vis, (int(tc[0]), int(tc[1])), (255, 255, 255), cv2.MARKER_CROSS, 24, 2)
    if row is not None and np.isfinite(row["x"]):
        cv2.drawMarker(vis, (int(row["x"]), int(row["y"])), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.rectangle(vis, (0, 0), (11 * len(text) + 16, 30), (0, 0, 0), -1)
    cv2.putText(vis, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def status(ms, mode, row) -> str:
    s = f"{ms:5.1f} ms  {mode}"
    if row is not None and np.isfinite(row["iou"]):
        s += f"  IoU {row['iou']:.3f}  err {row['err_px']:.1f} px"
    return s


# ===================================================================== runs
def run_frames(a, src, out: Path) -> dict:
    """Video, webcam or synthetic: track every frame (Task 1), measure (Task 2)."""
    W, H = src.size
    fps = src.fps
    max_frames = a.max_frames or (300 if isinstance(src, SyntheticSource) and not a.show else 0)
    (out / "task1").mkdir(parents=True, exist_ok=True)
    masks_dir = out / "task1" / "masks"
    mask_step = int(round(a.mask_every * fps)) if a.mask_every > 0 else 0
    if mask_step:
        masks_dir.mkdir(exist_ok=True)
    writer = (cv2.VideoWriter(str(out / "task1" / "overlay.mp4"),
                              cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)) if a.overlay else None)
    view = min(1.0, 1280 / W)                           # fit the window on screen
    if a.show:
        cv2.namedWindow(WIN)
        src.attach(WIN)
        if hasattr(src, "view_scale"):
            src.view_scale = view

    print(f"== {src.name}: {W}x{H} at {fps:.2f} fps, {src.n_total or '?'} frames ==", flush=True)
    tracker = AOTracker()
    rows, modes = [], {}
    t_track = 0.0
    i, paused = 0, False
    while not max_frames or i < max_frames:
        if not paused:
            frame, truth = src.read(i)
            if frame is None:
                break
            t0 = time.perf_counter()
            mask, ell = tracker.update(frame)                 # Task 1
            ms = 1000 * (time.perf_counter() - t0)
            t_track += ms / 1000
            mode = tracker.mode
            key = mode.split(" ")[0]
            modes[key] = modes.get(key, 0) + 1

            row = None
            if i % a.every == 0:                              # Task 2
                row = {"frame": i, "t": i / fps, "mode": mode, **measure_row(mask, ell, truth)}
                rows.append(row)
            if mask_step and i % mask_step == 0:
                cv2.imwrite(str(masks_dir / f"frame_{i:06d}.png"), mask)
            if writer is not None or a.show:
                vis = draw(frame, mask, ell, row, status(ms, mode, row), truth)
                if writer is not None:
                    writer.write(vis)
                if a.show:
                    cv2.imshow(WIN, cv2.resize(vis, None, fx=view, fy=view) if view < 1 else vis)
            if i % int(round(10 * fps)) == 0:
                pos = ("?" if row is None or not np.isfinite(row["x"])
                       else f"({row['x']:.0f}, {row['y']:.0f})")
                print(f"  t={i / fps:6.1f}s  {mode:24s} centroid {pos}", flush=True)
            i += 1
        if a.show:
            k = cv2.waitKeyEx(1)
            if k in (ord("q"), 27):
                break
            if k == ord(" "):
                paused = not paused
            elif k == ord("r"):
                tracker = AOTracker()
            else:
                src.key(k)
    src.close()
    if writer is not None:
        writer.release()
    if a.show:
        cv2.destroyAllWindows()
    if i == 0:
        sys.exit(f"no frames read from {src.name}")

    found = int(sum(np.isfinite(r["x"]) for r in rows))
    summary = {
        "input": src.name, "fps": fps, "size": [W, H], "frames": i,
        "task1": {"frames_measured": len(rows), "frames_with_ao": found,
                  "modes": modes, "ms_per_frame": 1000 * t_track / i},
    }
    print(f"AO found in {found}/{len(rows)} measured frames, "
          f"{summary['task1']['ms_per_frame']:.1f} ms/frame, modes {modes}", flush=True)
    summary["task2"] = write_task2(rows, fps / a.every, out / "task2", src.name)
    return summary


def find_gt(path: Path, explicit):
    """Ground-truth mask: --gt, else the dataset's sibling masks/ folder, else None."""
    if explicit:
        return Path(explicit)
    pairs = find_pairs(path)
    return pairs[0][1] if pairs else None


def pick_dataset_image(a) -> Path:
    """ONE random image from the dataset (optionally one difficulty group)."""
    root = Path(a.dataset)
    if not root.is_dir():
        sys.exit(f"no dataset at {root} (give its path after --dataset)")
    imgs = [p for p in list_images(root)
            if a.group is None or group_of(p, root).lower() == a.group.lower()]
    if not imgs:
        sys.exit(f"no images in {root}" + (f" for group {a.group}" if a.group else ""))
    seed = a.seed if a.seed is not None else int(np.random.SeedSequence().entropy % 2**31)
    img = imgs[np.random.default_rng(seed).integers(len(imgs))]
    print(f"dataset: {img.relative_to(root)} ({group_of(img, root)}), "
          f"seed {seed} (--seed {seed} repeats it)", flush=True)
    return img


def run_image(a, path: Path, out: Path) -> dict:
    """One image: full segmentation (Task 1), centroid (Task 2), IoU if a mask exists."""
    img = cv2.imread(str(path))
    if img is None:
        sys.exit(f"cannot read {path}")
    H, W = img.shape[:2]
    gt_path = find_gt(path, a.gt)
    gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) if gt_path else None
    if gt_path and gt is None:
        sys.exit(f"cannot read mask {gt_path}")
    print(f"== {path.name}: full segmentation"
          + (f", scored against {gt_path.name} ==" if gt is not None else " =="), flush=True)
    t0 = time.perf_counter()
    mask, ell = segment(img, return_ellipse=True)          # Task 1
    secs = time.perf_counter() - t0
    row = measure_row(mask, ell, gt)                       # Task 2 (+ checks)

    (out / "task1").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "task1" / "mask.png"), mask)
    vis = draw(img, mask, ell, row, status(1000 * secs, "detect", row), gt)
    side = np.hstack([img, vis, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
    cv2.imwrite(str(out / "task1" / "panel.png"), side)
    if a.show:
        view = min(1.0, 1800 / side.shape[1])
        cv2.imshow("image | result | mask  (any key = close)",
                   cv2.resize(side, None, fx=view, fy=view) if view < 1 else side)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    fin = lambda v: None if not np.isfinite(v) else float(v)  # noqa: E731
    return {
        "input": str(path), "size": [W, H], "gt": None if gt_path is None else str(gt_path),
        "task1": {"found": bool(mask.any()), "area_px": int((mask > 0).sum()),
                  "ellipse": ell, "iou": fin(row["iou"]), "seconds": secs},
        "task2": {"centroid": None if not np.isfinite(row["x"]) else (row["x"], row["y"]),
                  "ellipse_centre": None if ell is None else ell[0],
                  "err_px": fin(row["err_px"])},
    }


def main(argv=None) -> int:
    a = parse_args(argv)
    t0 = time.perf_counter()
    if a.synthetic:
        src, path = SyntheticSource(interactive=a.show), None
    elif a.dataset is not None:
        src, path = None, pick_dataset_image(a)
    elif a.input.isdigit() or Path(a.input).suffix.lower() in VIDEO_EXT:
        if not a.input.isdigit() and not Path(a.input).exists():
            sys.exit(f"no such file: {a.input}")
        src, path = VideoSource(a.input), None
    else:
        path = Path(a.input)
        if not path.exists():
            sys.exit(f"no such file: {path}")
        src = None

    name = src.name if src is not None else path.stem
    out = Path(a.out) if a.out else ROOT / "results" / "pipeline" / name
    out.mkdir(parents=True, exist_ok=True)
    summary = run_frames(a, src, out) if src is not None else run_image(a, path, out)
    summary["runtime_s"] = time.perf_counter() - t0
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=to_json))

    print(f"\n== done in {summary['runtime_s']:.0f} s, results in {out} ==", flush=True)
    t1, t2 = summary["task1"], summary["task2"]
    if "x_std_px" in t2:
        print(f"swing: std x {t2['x_std_px']:.1f} px, y {t2['y_std_px']:.1f} px; "
              f"period x {t2.get('x_period_s') or float('nan'):.2f} s, "
              f"y {t2.get('y_period_s') or float('nan'):.2f} s", flush=True)
    if "iou_mean" in t2:
        print(f"vs truth: IoU mean {t2['iou_mean']:.3f} (worst {t2['iou_worst']:.3f}), "
              f"centroid error median {t2['err_px_median']:.1f} px "
              f"(worst {t2['err_px_worst']:.1f} px)", flush=True)
    if t2.get("centroid"):
        print(f"centroid ({t2['centroid'][0]:.1f}, {t2['centroid'][1]:.1f}) px"
              + (f"; IoU {t1['iou']:.3f}, error {t2['err_px']:.1f} px"
                 if t1.get("iou") is not None else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())