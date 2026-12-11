"""Evaluate the real-time tracker on one or more videos (accuracy + timing).

    python tests/tracker_eval.py                                   # every video in dataset/videos
    python tests/tracker_eval.py dataset/videos/a.mp4 dataset/videos/b.mp4
    python tests/tracker_eval.py --ref-every 5 --max-frames 600

There are no ground-truth masks for the videos, so accuracy is measured against the
full segmentation pipeline (segment()) run on every --ref-every-th frame:
IoU(tracker mask, segment() mask) and the distance between their centres.

Timing is AOTracker.update() only (no drawing), per frame. As the brief says, the
initialisation (first detection) is excluded from the real-time statistics and
reported separately. Real-time = processing time < 1 / video FPS.
With --visualise the time to draw the overlay is measured too (brief: "provide
evidence and comparison when you have the visualisation on").

Writes to --out (default results/tracker_eval/):
    summary.txt          per video + ALL: frames processed, IoU (mean/median/min/<threshold),
                         Dice, precision, recall, centre error (as bulk_eval.py), ms per tracked
                         frame (re-detections excluded), ms over all frames, % real-time
    frames.csv           one row per frame: ms, mode, metrics vs reference (when computed)
    timing_<video>.png   processing time per frame vs the 1/FPS budget
    iou_<video>.png      IoU vs reference over time
    samples/             a few frames: tracker (green) vs full segmentation (magenta)
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root
from image_segmentation.main import segment  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bulk_eval import metrics  # noqa: E402  (same metrics as the dataset evaluation)
from image_segmentation.tracker import AOTracker  # noqa: E402


METRICS = ["iou", "dice", "precision", "recall", "centre_err"]


def draw(frame, mask, ref=None):
    out = frame.copy()
    m = mask > 0
    out[m] = (0.6 * out[m] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
    th = max(2, frame.shape[1] // 400)
    for mm, col in ((mask, (0, 255, 255)), (ref, (255, 0, 255))):
        if mm is not None:
            c, _ = cv2.findContours((mm > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, c, -1, col, th)
    return out


def evaluate(video, a, out_dir, writer):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"cannot open {video}")
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    budget = 1000.0 / fps
    tracker = AOTracker()
    ms, modes, draw_ms, idx_ref, refm = [], [], [], [], []   # refm: metrics dicts
    init_ms = None
    n_use = min(n_total, a.max_frames) if a.max_frames and n_total else (n_total or a.max_frames or 300)
    n_refs = max(1, (n_use - 1) // a.ref_every)              # reference frames expected
    sample_at = set(np.linspace(1, n_refs, a.samples).round().astype(int)) if a.samples else set()
    samples = Path(out_dir) / "samples"
    k = 0
    while True:
        ok, frame = cap.read()
        if not ok or (a.max_frames and k >= a.max_frames):
            break
        t = time.perf_counter()
        mask, _ = tracker.update(frame)
        dt = 1000 * (time.perf_counter() - t)
        if k == 0:
            init_ms = dt                                    # initialisation: excluded
        else:
            ms.append(dt)
            modes.append(tracker.mode.name.split("_")[0].lower())
        if a.visualise:
            t = time.perf_counter()
            vis = draw(frame, mask)
            cv2.putText(vis, f"FPS: {fps:.0f} / Processing time: {dt / 1000:.3f}s", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
            draw_ms.append(1000 * (time.perf_counter() - t))
        row = {"video": video.name, "frame": k, "ms": round(dt, 2), "mode": tracker.mode.name,
               **{m: "" for m in METRICS}}
        if k % a.ref_every == 0 and k > 0:                  # reference: full segmentation
            ref = segment(frame)
            m = metrics(mask, ref)                          # iou, dice, precision, recall, centre_err
            refm.append(m)
            idx_ref.append(k)
            v = m["iou"]
            row.update({key: round(val, 4) for key, val in m.items()})
            if len(idx_ref) in sample_at:                   # evenly spread sample frames
                samples.mkdir(parents=True, exist_ok=True)
                img = draw(frame, mask, ref)
                cv2.putText(img, f"{video.stem} frame {k}  IoU {v:.3f}  {dt:.1f} ms", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.imwrite(str(samples / f"{video.stem}_{k:05d}.jpg"), img)
        writer.writerow(row)
        k += 1
        if k % 10 == 0:
            print(f"\r  {video.name}: frame {k}/{n_total or '?'}  "
                  f"{np.mean(ms[-10:]) if ms else 0:.1f} ms/frame  mode {tracker.mode.name:18s}",
                  end="", flush=True)
    cap.release()
    print()
    if not ms:
        return None
    ms = np.array(ms)
    track = np.array([m == "track" for m in modes])
    res = {"video": video.name, "fps": fps, "frames": len(ms) + 1, "init_ms": init_ms,
           "budget": budget, "draw_ms": np.mean(draw_ms) if draw_ms else np.nan,
           "_ms": ms, "_track": track, "_refm": refm,
           "_ious": (idx_ref, [m["iou"] for m in refm])}
    res["ms_mean"] = ms[track].mean() if track.any() else np.nan
    res["realtime"] = 100 * np.mean(ms < budget)
    plots(res, out_dir)
    return res


def plots(r, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    stem = Path(r["video"]).stem
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(np.arange(1, len(r["_ms"]) + 1), r["_ms"], lw=0.8, label="tracker update")
    ax.axhline(r["budget"], color="red", ls="--", label=f"real-time budget 1/{r['fps']:.0f} s")
    ax.set(xlabel="frame", ylabel="processing time (ms)",
           ylim=(0, max(r["budget"] * 1.25, np.percentile(r["_ms"], 99) * 1.1)),
           title=f"{stem}: {r['ms_mean']:.1f} ms mean (tracked frames), "
                 f"{r['realtime']:.1f}% of all frames real-time")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / f"timing_{stem}.png", dpi=130)
    plt.close(fig)
    idx, ious = r["_ious"]
    if ious:
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(idx, ious, ".-", ms=4)
        ax.set(xlabel="frame", ylabel="IoU vs full segmentation", ylim=(0, 1.02),
               title=f"{stem}: mean IoU {np.mean(ious):.3f}")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(Path(out_dir) / f"iou_{stem}.png", dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", help="default: every .mp4/.avi/.mov in dataset/videos")
    ap.add_argument("--ref-every", type=int, default=10, help="full segmentation every N frames")
    ap.add_argument("--max-frames", type=int, default=0, help="per video (0 = all)")
    ap.add_argument("--samples", type=int, default=4, help="sample frames saved per video")
    ap.add_argument("--visualise", action="store_true", help="also time drawing the overlay")
    ap.add_argument("--threshold", type=float, default=0.8, help="count reference frames below this IoU")
    ap.add_argument("--out", default="results/tracker_eval")
    a = ap.parse_args()

    videos = [Path(v) for v in a.videos] or sorted(
        p for p in Path("dataset/videos").glob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov"))
    if not videos:
        sys.exit("no videos given or found in dataset/videos")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    with open(out / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "frame", "ms", "mode", *METRICS])
        w.writeheader()
        for k, v in enumerate(videos, 1):
            print(f"[{k}/{len(videos)}] {v}")
            r = evaluate(v, a, out, w)
            if r:
                results.append(r)
    if not results:
        sys.exit("nothing evaluated")

    thr = a.threshold
    head = (f"{'video':24s} {'frames':>6s} {'ref':>4s} | {'IoU mean':>8s} {'median':>6s} {'min':>6s} "
            f"{'<' + str(thr):>5s} {'Dice':>6s} {'prec':>6s} {'recall':>6s} {'centre px':>9s} | "
            f"{'ms track':>8s} {'med':>6s} {'p95':>6s} | {'ms all':>6s} {'%RT':>5s} {'%redet':>6s} "
            f"{'init ms':>7s}" + (f" {'draw ms':>7s}" if a.visualise else ""))
    lines = [f"Accuracy vs the full segment() pipeline on every {a.ref_every}th frame (no ground truth for"
             " videos): same metrics as bulk_eval.py.",
             "ms track = AOTracker.update() per frame, tracked frames only (re-detections and the first"
             " frame excluded); ms all = every frame except the first.",
             "%RT = frames (all) processed within 1/FPS; %redet = frames that needed a full re-detection.",
             "", head, "-" * len(head)]

    def line(name, rs):
        refm = [m for r in rs for m in r["_refm"]]
        v = lambda k: np.array([m[k] for m in refm]) if refm else np.array([np.nan])  # noqa: E731
        ms = np.concatenate([r["_ms"] for r in rs])
        tr = np.concatenate([r["_track"] for r in rs])
        budget = np.concatenate([np.full(len(r["_ms"]), r["budget"]) for r in rs])
        mt = ms[tr] if tr.any() else np.array([np.nan])
        iou_ = v("iou")
        s_ = (f"{name[:24]:24s} {sum(r['frames'] for r in rs):6d} {len(refm):4d} | "
              f"{np.nanmean(iou_):8.3f} {np.nanmedian(iou_):6.3f} {np.nanmin(iou_):6.3f} "
              f"{int(np.sum(iou_ < thr)):5d} {np.nanmean(v('dice')):6.3f} {np.nanmean(v('precision')):6.3f} "
              f"{np.nanmean(v('recall')):6.3f} {np.nanmedian(v('centre_err')):9.1f} | "
              f"{np.nanmean(mt):8.2f} {np.nanmedian(mt):6.2f} {np.nanpercentile(mt, 95):6.2f} | "
              f"{ms.mean():6.2f} {100 * np.mean(ms < budget):5.1f} {100 * np.mean(~tr):6.1f} "
              f"{np.mean([r['init_ms'] for r in rs]):7.0f}")
        if a.visualise:
            s_ += f" {np.nanmean([r['draw_ms'] for r in rs]):7.2f}"
        return s_

    lines += [line(r["video"], [r]) for r in results]
    if len(results) > 1:
        lines += ["-" * len(head), line("ALL", results)]
    total = sum(r["frames"] for r in results)
    lines += ["", f"{total} video frames processed in {len(results)} video(s); "
              f"average tracking time {np.nanmean(np.concatenate([r['_ms'][r['_track']] for r in results])):.2f}"
              " ms per frame (re-detections excluded)"]
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print("\n" + text + f"\n\nsaved to {out}/")


if __name__ == "__main__":
    main()